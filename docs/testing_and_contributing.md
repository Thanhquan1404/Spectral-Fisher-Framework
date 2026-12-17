# Testing, Verification & Contributing Guide

This guide describes the automated test suite, linting rules, YAML/notebook validation checks, and verification workflow for changes to the `SFF-OD` codebase.

---

## 1. Test Suite Structure (`tests/`)

| Suite | Directory | Coverage |
| :--- | :--- | :--- |
| **Architecture** | `tests/architecture/` | Static AST enforcement of Clean Architecture layer boundaries and forbidden catch-all module names (`utils.py`, `helpers.py`, `common.py`). |
| **Domain** | `tests/domain/` | Configuration entities, model contracts, RQ1–RQ3 result entities, and observability snapshot contracts. |
| **Application** | `tests/application/` | RQ1–RQ4 scenario orchestration (`test_rq1_effectiveness.py`, `test_rq2_robustness.py`, `test_rq2_acceleration_and_resume.py`, `test_rq3_synthetic.py`, `test_rq4_scalability.py`), `ProgressTracker`, and checkpoint resume logic. |
| **Infrastructure** | `tests/infrastructure/` | YAML schema & hardware config loading, model loaders & adapters (`SFF_OD` v1.0/v1.2/v2.0/v2.2, `DVM_AD`, `KNFST`, `DRLAD`, `NeuTraL_AD`, batched GPU equivalence), noise injection, synthetic generator, persistence stores, figure exporters, run combiners, CLI parsers, and notebook JSON validity. |
| **External** | `tests/external/` | Structured terminal logger (`test_structured_logger.py`) and Rich live dashboard (`test_rich_dashboard.py`). |
| **Shared Helpers** | `tests/shared_helpers/` | Unified $(1-\nu)$ quantile calibration and Friedman/Nemenyi/Holm-Wilcoxon statistical math. |

---

## 2. Running Tests & Linters

Configuration is defined in `pyproject.toml` (`testpaths = ["tests"]`, `addopts = "-v --strict-markers"`, Ruff `line-length = 100`, rules `["E", "F", "I", "W"]`).

```bash
# Run the complete test suite
uv run pytest

# Run Clean Architecture boundary checks
uv run pytest tests/architecture/

# Validate YAML schemas and hardware/config resolution after editing configs/
uv run pytest tests/infrastructure/test_configs_yaml_schema.py tests/infrastructure/test_hardware_and_config_loader.py

# Validate RQ4 aggregation, isolation, reporting, and multi-host combiner
uv run pytest tests/application/test_rq4_scalability.py tests/infrastructure/test_rq4_resource_and_isolation.py tests/infrastructure/test_rq4_reporting_and_combine.py

# Run Ruff linter across src/ and tests/
uv run ruff check src tests
```

---

## 3. Smoke Verification Commands

Before launching multi-hour experiments, verify environment health and run a minimal end-to-end smoke pass:

```bash
# 1. Verify Python, PyTorch, PyOD, psutil, and hardware device visibility
uv run python set-up/verify_env.py --strict

# 2. Fast single-dataset RQ1 smoke test
uv run python scripts/run_rq1.py --preset experiment/quick_smoke.yaml --models SFF_OD --datasets 14_glass --n-splits 2 --no-figures

# 3. Verify all notebooks parse cleanly
uv run pytest tests/infrastructure/test_notebooks_valid.py
```

---

## 4. Contributor Checklist

- **Respect Clean Architecture boundaries**: keep `src/domain/` free of third-party ML/IO imports and keep `models/` decoupled from `src/`.
- **Avoid catch-all files**: place helpers in descriptive, single-responsibility modules rather than `utils.py`, `helpers.py`, or `common.py`.
- **Keep HPO isolated**: never merge `configs/hpo/` search parameters directly into RQ1–RQ6 presets without documenting the change.
- **Avoid absolute local paths in YAML/code**: keep dataset, model, and output paths relative to the repository root (`configs/default.yaml`).
- **Verify before committing**: run `uv run pytest` (or targeted scenario/infrastructure suites) and `uv run ruff check src tests`.
