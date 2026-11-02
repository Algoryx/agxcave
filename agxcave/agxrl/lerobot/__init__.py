# Karam Daaboul | daaboul@fzi.de

"""LeRobot integration utilities for AGX Cave environments."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
    from .collectors import LeRobotCollector
    from .dataset_utils import get_features_from_env

__all__ = [
    "AgxCaveRobot",
    "AgxCaveRobotConfig",
    "get_features_from_env",
    "LeRobotCollector",
]


def __getattr__(name: str):
    """Keep public exports available without loading AGX for policy servers."""
    modules = {
        "AgxCaveRobot": ".agxcave_robot",
        "AgxCaveRobotConfig": ".agxcave_robot",
        "LeRobotCollector": ".collectors",
        "get_features_from_env": ".dataset_utils",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Lazy module exports require attribute lookup; these are not instance fields.
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
