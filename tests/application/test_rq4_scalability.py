"""Application unit tests for RQ4ScalabilityUseCase and rq4_aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.application.scenarios.rq4_scalability import (
    RQ4ScalabilityUseCase,
    compute_rq4_model_unit_totals,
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
    EvaluationMetrics,
    LoadedDataset,
    UnitExecutionOutcome,
    UnitResourceMetrics,
)
from src.domain.entities.observability import ProgressState
from src.infrastructure.persistence.experiment_result_store import FileExperimentResultStore
from src.infrastructure.persistence.rq4_checkpoint_store import RQ4CheckpointStore


class _FakeRepo:
    def list_available_datasets(self, subdir: str) -> tuple[str, ...]:
        return ("ds1", "ds2", "11_donors")

    def load_dataset(
        self, subdir: str, dataset_name: str, *, max_samples: int | None = None, seed: int = 42
    ) -> LoadedDataset:
        n = int(max_samples) if max_samples is not None else 40
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, 4)).astype(np.float32)
        y = np.zeros(n, dtype=np.int32)
        y[: max(2, n // 10)] = 1
        return LoadedDataset(
            name=dataset_name,
            subdir=subdir,
            X=X,
            y=y,
            n_samples=n,
            n_features=4,
            outlier_count=int(y.sum()),
        )


class _FakeSplitter:
    def split_stratified(self, X: Any, y: Any, *, n_splits: int, shuffle: bool = True, seed: int = 42):
        n = len(X)
        split = max(2, int(n * 0.8))
        return [
            DataFold(
                fold_index=idx,
                X_train=X[:split],
                y_train=y[:split],
                X_test=X[split:],
                y_test=y[split:],
            )
            for idx in range(1, n_splits + 1)
        ]


class _FakePreprocessor:
    def fit_transform_fold(
        self, X_train: Any, X_test: Any, *, scaler_name: str, seed: int = 42, drop_constant: bool = True
    ):
        return X_train, X_test, 0


class _FakeMonitor:
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_run_start(self, setup: Any, state: ProgressState) -> None:
        self.events.append("start")

    def update_progress(self, state: ProgressState) -> None:
        pass

    def emit_log(self, event: Any) -> None:
        self.events.append(event.category)

    def on_run_finish(self, state: ProgressState) -> None:
        self.events.append("finish")


class _FakeUnitRunner:
    def __init__(self, *, fail_model_at: dict[tuple[str, int], str] | None = None) -> None:
        self.calls: list[tuple[str, int, int, bool]] = []
        self.fail_model_at = fail_model_at or {}

    def execute_unit(
        self,
        *,
        spec: ModelSpec,
        hardware: HardwareProfile,
        seed: int,
        X_train_normal: Any,
        X_test: Any,
        y_test: Any,
        calibration_nu: float,
        effective_processors: int,
        fit_timeout_sec: float | None = None,
        predict_timeout_sec: float | None = None,
        poll_interval_ms: float = 15.0,
        use_subprocess: bool = False,
        is_warmup: bool = False,
    ) -> UnitExecutionOutcome:
        n_total_approx = len(X_train_normal) + len(X_test)
        self.calls.append((spec.name, len(X_train_normal), seed, is_warmup))

        for (m_name, fail_n), status in self.fail_model_at.items():
            if spec.name == m_name and n_total_approx >= int(fail_n * 0.7):
                return UnitExecutionOutcome(
                    status=status,
                    execution_device="cpu",
                    error_message=f"Simulated {status} at N~{fail_n}",
                )

        t_train = 0.002 * (len(X_train_normal) / 100.0)
        t_test = 0.001 * (len(X_test) / 100.0)
        return UnitExecutionOutcome(
            status="OK",
            execution_device="cpu",
            threshold=0.5,
            metrics=EvaluationMetrics(
                aucroc=0.91 if spec.name == "SFF_OD" else 0.84,
                aucpr=0.82 if spec.name == "SFF_OD" else 0.70,
                accuracy=0.88,
                mcc=0.65,
                f1=0.75,
                precision=0.77,
                recall=0.73,
            ),
            resources=UnitResourceMetrics(
                time_train=t_train,
                time_test=t_test,
                time_total=t_train + t_test,
                peak_memory_mb=120.0,
                memory_delta_mb=5.0,
                peak_memory_delta_mb=8.0,
                peak_vram_mb=None,
                train_throughput_sps=len(X_train_normal) / max(t_train, 1e-6),
                test_throughput_sps=len(X_test) / max(t_test, 1e-6),
            ),
        )


def _make_bundle(
    tmp_path: Path,
    *,
    rq4_mode: str,
    datasets: tuple[str, ...],
    subset_sizes: tuple[int, ...] = (),
    n_splits: int = 5,
    timing_repeats: int = 5,
    warmup_runs: int = 1,
) -> ExperimentBundle:
    models = {
        "SFF_OD": ModelSpec(
            name="SFF_OD",
            group="sff_od",
            family="spectral",
            adapter="sff_od",
            deterministic=True,
            device_policy="cpu",
        ),
        "IForest": ModelSpec(
            name="IForest",
            group="classical_baselines",
            family="classical",
            adapter="pyod_iforest",
            deterministic=False,
            device_policy="cpu",
        ),
    }
    return ExperimentBundle(
        preset_name="test_rq4",
        hardware=HardwareProfile(name="cpu_only", device="cpu", num_workers=2),
        protocol=ProtocolConfig(
            n_splits=n_splits,
            timing_repeats=timing_repeats,
            stochastic_seeds=(42, 43, 44, 45, 46),
            preprocessing=PreprocessingConfig(),
        ),
        paths=PathsConfig(outputs_experiments_dir=str(tmp_path / "outputs")),
        monitoring=MonitoringConfig(),
        data_pool=DataPoolConfig(
            pool_name="test_pool",
            subdir="Classical",
            max_samples=10000 if rq4_mode == "dataset_efficiency" else None,
            datasets=datasets,
            subset_sizes=subset_sizes,
        ),
        models=models,
        scenario=ScenarioConfig(
            scenario_name="rq4_scalability",
            rq_id="RQ4",
            options={
                "rq4_mode": rq4_mode,
                "timing_repeats": timing_repeats,
                "warmup_runs": warmup_runs,
                "donors_subset_sizes": list(subset_sizes),
                "skip_larger_on_failure": True,
                "isolate_subprocess_min_samples": 999999,
            },
        ),
    )


def test_rq4a_25_timed_runs_plus_warmup_and_resume(tmp_path: Path) -> None:
    bundle = _make_bundle(
        tmp_path,
        rq4_mode="dataset_efficiency",
        datasets=("ds1", "ds2"),
        n_splits=5,
        timing_repeats=5,
        warmup_runs=1,
    )
    runner = _FakeUnitRunner()
    ckpt_dir = tmp_path / "outputs" / "RQ4" / "run_a" / "checkpoints"
    use_case = RQ4ScalabilityUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        unit_runner=runner,
        result_store=FileExperimentResultStore(),
        checkpoint_store=RQ4CheckpointStore(ckpt_dir),
        resume=False,
    )
    summary = use_case.execute(bundle, run_id="run_a", host_tag="test_host", render_figures=False)
    # 2 datasets * 2 models * (5 folds * 5 repeats = 25 timed runs) = 100 timed units
    assert summary.total_units == 100
    assert summary.succeeded_units == 100
    assert summary.failed_units == 0
    # Warmups = 2 datasets * 2 models * 1 warmup = 4; timed = 100
    assert sum(1 for c in runner.calls if c[3]) == 4
    assert sum(1 for c in runner.calls if not c[3]) == 100

    # Check deterministic vs stochastic seeds on IForest (42..46) vs SFF_OD (always 42)
    iforest_seeds = {c[2] for c in runner.calls if c[0] == "IForest" and not c[3]}
    sff_seeds = {c[2] for c in runner.calls if c[0] == "SFF_OD" and not c[3]}
    assert iforest_seeds == {42, 43, 44, 45, 46}
    assert sff_seeds == {42}

    assert len(summary.efficiency_summaries) == 2
    assert any(e.model_name == "SFF_OD" and e.is_pareto_aucroc for e in summary.efficiency_summaries)

    # Resume run must execute zero new calls
    runner2 = _FakeUnitRunner()
    use_case2 = RQ4ScalabilityUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        unit_runner=runner2,
        result_store=FileExperimentResultStore(),
        checkpoint_store=RQ4CheckpointStore(ckpt_dir),
        resume=True,
    )
    summary2 = use_case2.execute(bundle, run_id="run_a", host_tag="test_host", render_figures=False)
    assert summary2.succeeded_units == 100
    assert len(runner2.calls) == 0


def test_rq4b_oom_breakdown_and_auto_skip_larger_sizes(tmp_path: Path) -> None:
    bundle = _make_bundle(
        tmp_path,
        rq4_mode="donors_ladder",
        datasets=("11_donors",),
        subset_sizes=(100, 200, 400),
        n_splits=2,
        timing_repeats=2,
        warmup_runs=1,
    )
    runner = _FakeUnitRunner(fail_model_at={("IForest", 200): "OOM"})
    ckpt_dir = tmp_path / "outputs" / "RQ4" / "run_b" / "checkpoints"
    setup = build_setup_summary_from_experiment(bundle, run_id="run_b")
    totals = compute_rq4_model_unit_totals(
        bundle.models,
        rq4_mode="donors_ladder",
        n_datasets=1,
        sample_sizes=(100, 200, 400),
        n_splits=2,
        timing_repeats=2,
    )
    tracker = ProgressTracker(setup=setup, monitor=_FakeMonitor(), model_total_units=totals)

    use_case = RQ4ScalabilityUseCase(
        data_repository=_FakeRepo(),
        cv_splitter=_FakeSplitter(),
        preprocessor=_FakePreprocessor(),
        unit_runner=runner,
        result_store=FileExperimentResultStore(),
        checkpoint_store=RQ4CheckpointStore(ckpt_dir),
        resume=False,
    )
    summary = use_case.execute(
        bundle,
        run_id="run_b",
        host_tag="test_host",
        tracker=tracker,
        render_figures=False,
    )
    # 3 sizes * 2 models * 4 runs = 24 total units
    # SFF_OD: 12 OK; IForest@100: 4 OK; IForest@200: 1 OOM + 3 SKIPPED; IForest@400: 4 SKIPPED
    assert summary.total_units == 24
    assert summary.succeeded_units == 16
    assert summary.oom_units == 1
    assert summary.skipped_units == 7
    assert tracker.state.status == "COMPLETED"
    assert tracker.state.counters.completed_units == 24

    # IForest must NEVER be invoked at N=400
    iforest_400_calls = [c for c in runner.calls if c[0] == "IForest" and c[1] > 250]
    assert iforest_400_calls == []

    # Scaling exponents computed cleanly for SFF_OD
    sff_train_exp = next(
        e for e in summary.scaling_exponents if e.model_name == "SFF_OD" and e.phase == "train"
    )
    assert sff_train_exp.alpha is not None
    assert sff_train_exp.max_completed_size == 400
    iforest_exp = next(
        e for e in summary.scaling_exponents if e.model_name == "IForest" and e.phase == "train"
    )
    assert iforest_exp.breakdown_size == 200
    assert iforest_exp.breakdown_reason == "OOM"
