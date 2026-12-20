"""MIFSift – conditional feature selection for classification."""

from .api import METHODS, select
from .data import Config
from .devices import device_info
from .patterns import PatternSelector, discover_sequences
from .quick import quick_select
from .recommend import Recommendation, recommend
from .rules import RuleSelector, discover_rules
from .selector import MIFSiftSelector
from .sequences import SequenceSelector, select_sequences
from .temporal import UnconfirmedSelectionWarning
from .visualization import FeatureReport, visualize

__version__ = "0.10.0"
__all__ = [
    "METHODS",
    "Config",
    "FeatureReport",
    "MIFSiftSelector",
    "PatternSelector",
    "Recommendation",
    "RuleSelector",
    "SequenceSelector",
    "UnconfirmedSelectionWarning",
    "device_info",
    "discover_rules",
    "discover_sequences",
    "quick_select",
    "recommend",
    "select",
    "select_sequences",
    "visualize",
]
