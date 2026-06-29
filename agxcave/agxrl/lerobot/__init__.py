# Karam Daaboul | daaboul@fzi.de

"""LeRobot integration utilities for AGX Cave environments."""

__all__ = [
    "get_features_from_env",  # type: ignore
    "LeRobotCollector",  # type: ignore
    "AgxCaveRobot",  # type: ignore
    "AgxCaveRobotConfig",  # type: ignore
]


def __getattr__(name: str):
    if name == "get_features_from_env":
        from .dataset_utils import get_features_from_env

        return get_features_from_env
    if name == "LeRobotCollector":
        from .collectors import LeRobotCollector

        return LeRobotCollector
    if name in {"AgxCaveRobot", "AgxCaveRobotConfig"}:
        from .agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig

        return {"AgxCaveRobot": AgxCaveRobot, "AgxCaveRobotConfig": AgxCaveRobotConfig}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
