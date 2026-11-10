"""
Model Registry and Factory for Anomaly Detection.

Resolves model classes from string identifiers and instantiates them with
configured hyperparameters.
"""

from __future__ import annotations
from typing import Any, Dict

from domain.base_detector import BaseAnomalyDetector
from models.sff_od import SFF_OD
from models.dvm_ad import DVM_AD_Adapter
from models.knfst import KNFST_Adapter
from models.neutralad import NeuTraLAD_Adapter
from models.drlad import DRLAD_Adapter

MODEL_REGISTRY: Dict[str, type[BaseAnomalyDetector]] = {
    "SFF_OD": SFF_OD,
    "SFF": SFF_OD,
    "DVM_AD": DVM_AD_Adapter,
    "DVM": DVM_AD_Adapter,
    "KNFST": KNFST_Adapter,
    "NeuTraLAD": NeuTraLAD_Adapter,
    "NeuTraL_AD": NeuTraLAD_Adapter,
    "DRLAD": DRLAD_Adapter,
    "DRL_AD": DRLAD_Adapter,
}


def create_model(name: str, params: Dict[str, Any] | None = None, **kwargs) -> BaseAnomalyDetector:
    """
    Factory function to instantiate a model by name.

    Parameters
    ----------
    name : str
        Model name (e.g. 'SFF_OD', 'DVM_AD', 'KNFST', 'NeuTraLAD', 'DRLAD').
    params : dict, optional
        Hyperparameters passed to the model constructor.
    **kwargs : optional
        Additional keyword arguments merged into params.

    Returns
    -------
    model : BaseAnomalyDetector
    """
    clean_name = name.strip()
    if clean_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models are: {sorted(set(MODEL_REGISTRY.keys()))}"
        )

    model_cls = MODEL_REGISTRY[clean_name]
    merged_kwargs = params.copy() if params else {}
    merged_kwargs.update(kwargs)

    # Filter out unused kwargs that don't belong to the class
    import inspect
    sig = inspect.signature(model_cls.__init__)
    valid_args = set(sig.parameters.keys()) - {"self"}
    filtered_kwargs = {k: v for k, v in merged_kwargs.items() if k in valid_args}

    return model_cls(**filtered_kwargs)


get_model = create_model

