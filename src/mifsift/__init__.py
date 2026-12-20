"""MIFSift – conditional feature selection for classification."""

from .api import METHODS, select
from .data import Config
from .devices import device_info
from .quick import quick_select
from .recommend import Recommendation, recommend
from .visualization import FeatureReport, visualize

__version__ = "0.5.0"
__all__ = [
    "METHODS",
    "Config",
    "FeatureReport",
    "Recommendation",
    "device_info",
    "quick_select",
    "recommend",
    "select",
    "visualize",
]
