"""MIFSift – conditional feature selection for classification."""

from .api import METHODS, select
from .auto import AutoSelector, auto_select
from .cleaning import clean_features
from .data import Config
from .devices import device_info
from .graphs import GraphSelector, discover_graphs
from .knockoffs import gaussian_knockoffs
from .patterns import PatternSelector, discover_sequences
from .pruning import dependence_report, prune_redundancy
from .quick import quick_select
from .recommend import Recommendation, recommend
from .resources import resource_info
from .rules import RuleSelector, discover_rules
from .selector import MIFSiftSelector
from .sequences import SequenceSelector, select_sequences
from .sources import BatchSource
from .states import StateSelector, discover_states
from .stream import select_stream
from .tabular import FeatureGenerator, generate_features
from .temporal import UnconfirmedSelectionWarning
from .visualization import FeatureReport, visualize

__version__ = "0.10.6"
__all__ = [
    "METHODS",
    "AutoSelector",
    "BatchSource",
    "Config",
    "FeatureGenerator",
    "FeatureReport",
    "GraphSelector",
    "MIFSiftSelector",
    "PatternSelector",
    "Recommendation",
    "RuleSelector",
    "SequenceSelector",
    "StateSelector",
    "UnconfirmedSelectionWarning",
    "auto_select",
    "clean_features",
    "dependence_report",
    "device_info",
    "discover_graphs",
    "discover_rules",
    "discover_sequences",
    "discover_states",
    "gaussian_knockoffs",
    "generate_features",
    "prune_redundancy",
    "quick_select",
    "recommend",
    "resource_info",
    "select",
    "select_sequences",
    "select_stream",
    "visualize",
]
