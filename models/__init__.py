"""External standalone baseline and SFF-OD model definitions stored outside src/."""

from __future__ import annotations

from ._base import StandaloneDetectorBase
from .sff_od import SFF_OD
from .sff_od_v1_2 import SFF_OD_v1_2
from .sff_od_v2 import SFF_OD_v2
from .sff_od_v2_2 import SFF_OD_v2_2
from .w_matrix import construct_W

__all__ = [
    "StandaloneDetectorBase",
    "SFF_OD",
    "SFF_OD_v1_2",
    "SFF_OD_v2",
    "SFF_OD_v2_2",
    "construct_W",
]
