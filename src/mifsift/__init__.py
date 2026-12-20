"""MIFSift – conditional feature selection for classification."""

from .api import METHODS, select
from .data import Config
from .devices import device_info
from .quick import quick_select
from .recommend import Recommendation, recommend
from .selector import MIFSiftSelector
from .temporal import UnconfirmedSelectionWarning
from .visualization import FeatureReport, visualize

__version__ = "0.8.2"
__all__ = [
    "METHODS",
    "Config",
    "FeatureReport",
    "MIFSiftSelector",
    "Recommendation",
    "UnconfirmedSelectionWarning",
    "device_info",
    "quick_select",
    "recommend",
    "select",
    "visualize",
]
