from .config_agxcave import AgxCaveRobotConfig

__all__ = ["AgxCaveRobot", "AgxCaveRobotConfig"]


def __getattr__(name: str):
    if name == "AgxCaveRobot":
        from .agxcave_robot import AgxCaveRobot

        return AgxCaveRobot
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
