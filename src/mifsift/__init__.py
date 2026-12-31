"""MIFSift – conditional feature selection for classification."""

from .adaptive import adaptive_cutoff
from .alerts import allocate_alerts
from .api import METHODS, select
from .asof import as_of_split
from .auto import AutoSelector, auto_select
from .cards import audit_contributions, transform_cost
from .certificate import information_loss
from .cleaning import clean_features
from .comparison import compare_alerts
from .costs import decision_cost, optimize_cutoff
from .data import Config
from .decay import DecayFeatures
from .decision import OperatingPolicy
from .devices import device_info
from .event_tests import event_tests
from .feature_plan import FeaturePlan
from .graphs import GraphSelector, discover_graphs
from .intervals import TemporalFeatures
from .knockoffs import gaussian_knockoffs
from .monitor import diagnose_drift
from .neighbors import HistoricalNeighbors, nearest_positive_tail
from .operating import audit_cutoff, calibrate_cutoff, low_fpr
from .patterns import PatternSelector, discover_sequences
from .prior import prior_information
from .pruning import dependence_report, prune_redundancy
from .quick import quick_select
from .recommend import Recommendation, recommend
from .reduction import ReductionSelector, reduction_path
from .resources import resource_info
from .rules import RuleSelector, discover_rules
from .selector import MIFSiftSelector
from .sequences import SequenceSelector, select_sequences
from .sources import BatchSource
from .states import StateSelector, discover_states
from .stream import STREAM_METHODS, select_stream
from .tabular import FeatureGenerator, generate_features
from .temporal import UnconfirmedSelectionWarning
from .vectors import EmbeddingFeatures, VectorSpec
from .visualization import FeatureReport, visualize

__version__ = "0.10.11"
__all__ = [
    "METHODS",
    "STREAM_METHODS",
    "AutoSelector",
    "BatchSource",
    "Config",
    "DecayFeatures",
    "EmbeddingFeatures",
    "FeatureGenerator",
    "FeaturePlan",
    "FeatureReport",
    "GraphSelector",
    "HistoricalNeighbors",
    "MIFSiftSelector",
    "OperatingPolicy",
    "PatternSelector",
    "Recommendation",
    "ReductionSelector",
    "RuleSelector",
    "SequenceSelector",
    "StateSelector",
    "TemporalFeatures",
    "UnconfirmedSelectionWarning",
    "VectorSpec",
    "adaptive_cutoff",
    "allocate_alerts",
    "as_of_split",
    "audit_contributions",
    "audit_cutoff",
    "auto_select",
    "calibrate_cutoff",
    "clean_features",
    "compare_alerts",
    "decision_cost",
    "dependence_report",
    "device_info",
    "diagnose_drift",
    "discover_graphs",
    "discover_rules",
    "discover_sequences",
    "discover_states",
    "event_tests",
    "gaussian_knockoffs",
    "generate_features",
    "information_loss",
    "low_fpr",
    "nearest_positive_tail",
    "optimize_cutoff",
    "prior_information",
    "prune_redundancy",
    "quick_select",
    "recommend",
    "reduction_path",
    "resource_info",
    "select",
    "select_sequences",
    "select_stream",
    "transform_cost",
    "visualize",
]
