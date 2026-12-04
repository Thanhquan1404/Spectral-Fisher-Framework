"""Typed external model catalog mapping ModelSpec.adapter keys outside src/.

Maps RQ1-RQ5 adapter keys to untouched/root storage (SFF-OD/, models/) or lazy PyOD classes.
No YAML files or checkpoint artifacts live inside models/.
"""

from __future__ import annotations

from src.domain.entities.model_runtime import ModelSourceSpec

DEFERRED_RQ6_ADAPTERS: frozenset[str] = frozenset(
    {
        "nn_euclidean",
        "nn_covariance",
        "nn_global_scatter",
    }
)

_MODEL_SOURCE_MAP: dict[str, ModelSourceSpec] = {
    # Proposed framework & RQ5.2 identity ablation (SFF-OD stored in models/ folder)
    "sff_od": ModelSourceSpec(
        adapter_key="sff_od",
        origin="models_folder",
        target="sff_od.py",
        symbol="SFF_OD",
        adapter_kind="sff_od",
        supports_transform=True,
    ),
    "sff_od_v1_2": ModelSourceSpec(
        adapter_key="sff_od_v1_2",
        origin="models_folder",
        target="sff_od_v1_2.py",
        symbol="SFF_OD_v1_2",
        adapter_kind="sff_od_v1_2",
        supports_transform=True,
    ),
    "sff_od_v2": ModelSourceSpec(
        adapter_key="sff_od_v2",
        origin="models_folder",
        target="sff_od_v2.py",
        symbol="SFF_OD_v2",
        adapter_kind="sff_od_v2",
        supports_transform=True,
    ),
    "sff_od_v2_2": ModelSourceSpec(
        adapter_key="sff_od_v2_2",
        origin="models_folder",
        target="sff_od_v2_2.py",
        symbol="SFF_OD_v2_2",
        adapter_kind="sff_od_v2_2",
        supports_transform=True,
    ),
    "sff_od_nograph": ModelSourceSpec(
        adapter_key="sff_od_nograph",
        origin="models_folder",
        target="sff_od.py",
        symbol="SFF_OD",
        adapter_kind="sff_od",
        supports_transform=True,
    ),
    # Author baselines stored purely as Python modules inside /models
    "dvm_ad": ModelSourceSpec(
        adapter_key="dvm_ad",
        origin="models_folder",
        target="dvm_ad.py",
        symbol="DVM_AD_Adapter",
        adapter_kind="author_baseline",
        supports_transform=True,
    ),
    "knfst": ModelSourceSpec(
        adapter_key="knfst",
        origin="models_folder",
        target="knfst.py",
        symbol="KNFST_Adapter",
        adapter_kind="author_baseline",
        supports_transform=True,
    ),
    "drlad": ModelSourceSpec(
        adapter_key="drlad",
        origin="models_folder",
        target="drlad.py",
        symbol="DRLAD_Adapter",
        adapter_kind="author_baseline",
        supports_transform=False,
    ),
    "neutral_ad": ModelSourceSpec(
        adapter_key="neutral_ad",
        origin="models_folder",
        target="neutralad.py",
        symbol="NeuTraLAD_Adapter",
        adapter_kind="author_baseline",
        supports_transform=False,
    ),
    # Classical, spectral & deep baselines from PyOD (imported lazily)
    "pyod_ocsvm": ModelSourceSpec(
        adapter_key="pyod_ocsvm",
        origin="external_pyod",
        target="pyod.models.ocsvm",
        symbol="OCSVM",
        adapter_kind="pyod",
    ),
    "pyod_knn": ModelSourceSpec(
        adapter_key="pyod_knn",
        origin="external_pyod",
        target="pyod.models.knn",
        symbol="KNN",
        adapter_kind="pyod",
    ),
    "pyod_iforest": ModelSourceSpec(
        adapter_key="pyod_iforest",
        origin="external_pyod",
        target="pyod.models.iforest",
        symbol="IForest",
        adapter_kind="pyod",
    ),
    "pyod_lof": ModelSourceSpec(
        adapter_key="pyod_lof",
        origin="external_pyod",
        target="pyod.models.lof",
        symbol="LOF",
        adapter_kind="pyod",
    ),
    "pyod_ecod": ModelSourceSpec(
        adapter_key="pyod_ecod",
        origin="external_pyod",
        target="pyod.models.ecod",
        symbol="ECOD",
        adapter_kind="pyod",
    ),
    "pyod_copod": ModelSourceSpec(
        adapter_key="pyod_copod",
        origin="external_pyod",
        target="pyod.models.copod",
        symbol="COPOD",
        adapter_kind="pyod",
    ),
    "pyod_pca": ModelSourceSpec(
        adapter_key="pyod_pca",
        origin="external_pyod",
        target="pyod.models.pca",
        symbol="PCA",
        adapter_kind="pyod",
    ),
    "pyod_deepsvdd": ModelSourceSpec(
        adapter_key="pyod_deepsvdd",
        origin="external_pyod",
        target="pyod.models.deep_svdd",
        symbol="DeepSVDD",
        adapter_kind="pyod",
    ),
    "pyod_autoencoder": ModelSourceSpec(
        adapter_key="pyod_autoencoder",
        origin="external_pyod",
        target="pyod.models.auto_encoder",
        symbol="AutoEncoder",
        adapter_kind="pyod",
    ),
    "pyod_lunar": ModelSourceSpec(
        adapter_key="pyod_lunar",
        origin="external_pyod",
        target="pyod.models.lunar",
        symbol="LUNAR",
        adapter_kind="pyod",
    ),
    "pyod_dif": ModelSourceSpec(
        adapter_key="pyod_dif",
        origin="external_pyod",
        target="pyod.models.dif",
        symbol="DIF",
        adapter_kind="pyod",
    ),
}


def resolve_model_source(adapter_key: str) -> ModelSourceSpec:
    """Resolve external storage metadata for an adapter key configured in configs/model/*.yaml."""
    normalized = adapter_key.strip()
    if normalized in DEFERRED_RQ6_ADAPTERS:
        raise NotImplementedError(
            f"RQ6 metric ablation adapter {normalized!r} is deferred until RQ1-RQ5 are qualified."
        )
    if normalized not in _MODEL_SOURCE_MAP:
        available = sorted(_MODEL_SOURCE_MAP.keys())
        raise KeyError(
            f"Unknown model adapter key {adapter_key!r}. Registered adapters: {available}"
        )
    return _MODEL_SOURCE_MAP[normalized]


def list_registered_adapters() -> tuple[str, ...]:
    """Return sorted list of active adapter keys."""
    return tuple(sorted(_MODEL_SOURCE_MAP.keys()))
