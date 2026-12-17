# Architecture & Extension Guide (`src/` & `models/`)

The Spectral Fisher Framework benchmark suite follows **Clean Architecture** with strict unidirectional dependencies verified statically by AST tests (`tests/architecture/test_layer_boundaries.py`).

---

## 1. Layer Architecture & Dependency Rule

```mermaid
flowchart TB
    EXT["External Layer (src/external/)
    StructuredTerminalLogger, RichDashboard, ProgressStateReader"]
    INF["Infrastructure Layer (src/infrastructure/)
    Data loaders, Model adapters, Runners, Persistence, Figures, Stats, HardwareGovernor"]
    APP["Application Layer (src/application/)
    RQ1..RQ4 Use Cases, Fold preparation, Aggregation, ProgressTracker"]
    DOM["Domain Layer (src/domain/)
    Pure Python Entities & Port Protocols (zero ML/IO imports)"]
    SH["Shared Helpers (src/shared_helpers/)
    YAML config loader, Hardware resolver, Quantile calibration, Stats math"]
    MOD["Standalone Models (models/)
    SFF_OD v1.0..v2.2, DVM_AD, KNFST, DRLAD, NeuTraL_AD"]

    INF --> APP
    INF --> DOM
    INF --> SH
    INF --> MOD
    EXT --> DOM
    EXT --> SH
    APP --> DOM
    APP --> SH
```

### Layer Contracts

| Layer | Directory | Allowed Dependencies | Forbidden Dependencies |
| :--- | :--- | :--- | :--- |
| **Domain** | `src/domain/` | Python standard library only | `numpy`, `scipy`, `pandas`, `sklearn`, `torch`, `pyod`, `yaml`, `pydantic`, `matplotlib`, `rich`, `psutil`, `os`, `io`, `pathlib`, outer `src.*` layers |
| **Application** | `src/application/` | `src/domain/`, `src/shared_helpers/`, stdlib (`numpy` / `statistics` math where needed) | `src/infrastructure/`, `src/external/` |
| **External** | `src/external/` | `src/domain/`, `src/shared_helpers/`, `rich` | `src/application/`, `src/infrastructure/` |
| **Infrastructure** | `src/infrastructure/` | `src/domain/`, `src/application/`, `src/shared_helpers/`, `models/`, third-party ML/IO | — |
| **Standalone Models** | `models/` | `numpy`, `scipy`, `sklearn`, `torch` | Any import from `src.*` |

Additionally, `tests/architecture/test_layer_boundaries.py` forbids generic catch-all filenames (`utils.py`, `helpers.py`, `common.py`) inside `src/` so every helper remains single-purpose and clearly named.

---

## 2. Core Domain Entities & Port Protocols

### Entities (`src/domain/entities/`)
- `experiment_config.py`: `ExperimentBundle`, `ModelSpec`, `DataPoolConfig`, `ScenarioConfig`, `ProtocolConfig`, `PreprocessingConfig`, `HardwareProfile`, `PathsConfig`, `MonitoringConfig`.
- `experiment_results.py`: `LoadedDataset`, `DataFold`, `EvaluationMetrics`, `UnitResourceMetrics`, `RQ1UnitResult`, `RQ2UnitResult`, `RQ3UnitResult`, `RQ4UnitResult`, aggregated summaries (`DatasetModelSummary`, `RQ2NoiseLevelSummary`, `RQ2DegradationSummary`, `RQ3ArchetypeSummary`, `RQ4ScaleSummary`, `RQ4ModelEfficiencySummary`, `RQ4ScalingExponent`, `RQ4CrossHostCalibration`), and `StatisticalTestReport`.
- `model_runtime.py`: `ModelSourceSpec`, `ModelCapabilities`, `LoadedRawModel`, `BatchedUnitSpec`, `BatchedUnitResult`.
- `observability.py`: `ExperimentSetupSummary`, `LogEvent`, `ProgressState`.
- `hardware_exceptions.py`: `MemoryPressureExceededException`, `ThermalThresholdExceededException`, `GpuPressureExceededException`.

### Ports (`src/domain/ports/`)
- **Data & Execution (`experiment_ports.py`)**: `DataRepositoryPort`, `CVSplitterPort`, `PreprocessorPort`, `NoiseInjectorPort`, `SyntheticGeneratorPort`, `MetricEvaluatorPort`, `ResourceTrackerPort`, `StatisticalTestPort`, `ResultPersistencePort`, `ReportingPort`, `RQ2ReportingPort`, `RQ3ReportingPort`, `RQ4ReportingPort`.
- **Models (`model_ports.py`)**: `ModelPort` (`fit`, `decision_function`, `predict_scores`, `transform`, `get_params`), `ModelLoaderPort`, `ModelAdapterFactoryPort`.
- **Observability (`observability_ports.py`)**: `ProgressSnapshotStorePort`, `ExternalMonitorPort`.
- **Hardware Telemetry (`hardware_telemetry_ports.py`)**: `HardwareTelemetryPort`.

---

## 3. Model Loading & Adapter Wiring

1. **`configs/model/*.yaml`** declares each detector's `family`, `adapter`, `deterministic` flag, `device_policy` (`"cpu"` or `"profile"`), and default `params`.
2. **`src/infrastructure/models/model_source_map.py`** maps each `adapter` key via `ModelSourceSpec` to either:
   - a standalone module in `models/` (`origin="models_folder"`), such as `sff_od.py`, `sff_od_v1_2.py`, `sff_od_v2.py`, `sff_od_v2_2.py`, `dvm_ad.py`, `knfst.py`, `drlad.py`, `neutralad.py`, or
   - a lazy-imported PyOD detector (`origin="external_pyod"`), such as `OCSVM`, `KNN`, `IForest`, `LOF`, `ECOD`, `COPOD`, `PCA`, `DeepSVDD`, `AutoEncoder`, `LUNAR`, `DIF`.
3. **`StorageModelLoader`** dynamically loads the raw class and resolves hyperparameters/device policy through `hyperparameter_resolver.py`.
4. **`ModelAdapterFactory`** wraps the raw model in an adapter implementing `ModelPort`, exposing a uniform `fit(X_train)` -> `decision_function(X)` -> `predict_scores(X, threshold)` contract to all RQ1–RQ4 use cases.

---

## 4. Extending the Framework

### Adding a New Standalone Detector
1. Implement the detector class in `models/<my_detector>.py` inheriting `StandaloneDetectorBase` (`models/_base.py`) with `fit(X, y=None)` and `decision_function(X)` (higher score = more anomalous). Do **not** import anything from `src/` or apply internal feature scaling.
2. Register a `ModelSourceSpec` entry in `src/infrastructure/models/model_source_map.py` and wire any custom adapter handling in `src/infrastructure/models/adapter_factory.py` if needed.
3. Add the model entry under `configs/model/` (or a new model YAML group).
4. Add unit and adapter contract tests under `tests/infrastructure/`.

### Adding a New Experiment Scenario
1. Define scenario-specific unit/summary entities in `src/domain/entities/experiment_results.py` and any required persistence/reporting ports in `src/domain/ports/experiment_ports.py`.
2. Implement the orchestration use case in `src/application/scenarios/` depending only on Domain ports and `src/shared_helpers/`.
3. Implement persistence (`src/infrastructure/persistence/`) and figure export (`src/infrastructure/reporting/`) adapters plus a thin CLI wiring script under `scripts/`.
4. Verify layer boundaries with `uv run pytest tests/architecture/test_layer_boundaries.py`.
