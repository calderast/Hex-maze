from . import core, utils, barrier_shift, plotting

from .core import *
from .utils import *
from .barrier_shift import *
from .plotting import *

__all__ = core.__all__ + utils.__all__ + barrier_shift.__all__ + plotting.__all__

# The reinforcement learning models that used to be importable from hexmaze, which are in hex-maze-rl now
_MOVED_TO_HEXMAZE_RL = {
    "HexMazeTDLearner", "KrauszDualLearner", "SWRDualLearner", "PersistenceLearner", "BaseHexLearner", "UpdateRule",
    "UpdateEvent", "RetrievalRule", "LocalRetrieval", "BestSweptRetrieval", "BestSweptOrCachedRetrieval",
    "FurthestSweptRetrieval", "pool_sweeps", "TDLambdaRule", "ModelBasedRule", "SWRRule", "ChoiceRule",
    "PersistenceRule", "fit_many", "fit_hierarchical", "HierarchicalFit", "save_hierarchical_fit",
    "load_hierarchical_fit", "RescorlaWagner", "BayesianPortLearner", "HiddenStatePortLearner",
    "BayesianHiddenStatePortLearner", "port_values_per_trial",
}


def __getattr__(name):
    # Say where the reinforcement learning models went, instead of just that they're not here
    if name in _MOVED_TO_HEXMAZE_RL:
        raise ImportError(
            f"{name} moved from hexmaze to its own package, hex-maze-rl. Install it with `pip install hex-maze-rl`, "
            f"then import it from hexmaze_rl instead (`from hexmaze_rl import {name}`). To keep importing it from "
            f"hexmaze, install hex-maze-neuro<2."
        )
    raise AttributeError(f"module 'hexmaze' has no attribute {name!r}")
