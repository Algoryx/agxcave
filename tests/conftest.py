"""Shared fixtures and isolation for parallel tests."""

from collections.abc import Generator
from importlib.metadata import version
from importlib.util import find_spec
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import sys

import pytest

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


def pytest_configure(config: pytest.Config) -> None:
    if find_spec("lerobot") is not None:
        _isolate_lerobot_logs(config)
    if sys.platform == "darwin" and version("numpy") == "2.2.6":
        # NumPy 2.2.6/Accelerate emits these warnings for finite matrix products on macOS.
        config.addinivalue_line(
            "filterwarnings",
            r"ignore:(divide by zero|overflow|invalid value) encountered in matmul:RuntimeWarning:artificial_terrains\.utils\.artificial_shapes",
        )


def _isolate_lerobot_logs(config: pytest.Config) -> None:
    """Isolate lerobot logs into temporary directory.

    LeRobot creates loggers during test imports, before fixtures run, so we
    configure a separate log directory for each pytest process before collection
    to prevent workers from writing to the same files.
    """

    # Initialize PyArrow before LeRobot's policy stack to avoid a Windows
    # startup crash caused by PyArrow 24's bundled mimalloc. See
    # _plan/lerobot-windows-startup.md for more details.
    import pyarrow  # noqa: F401

    # This prevents import sorting from importing pyarrow after lerobot:
    # isort: split

    from lerobot.async_inference import helpers

    directory = TemporaryDirectory(prefix="agxcave-pytest-logs-")
    config.add_cleanup(directory.cleanup)
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    handlers: list[logging.FileHandler] = []

    def get_logger(name: str, log_to_file: bool = True) -> logging.Logger:
        log_file = Path(directory.name) / f"{name}.log" if log_to_file else None
        helpers.init_logging(log_file=log_file, display_pid=False)
        # init_logging replaces root handlers; retain every file handler so it
        # can be closed before the temporary directory is removed.
        handlers.extend(handler for handler in logging.getLogger().handlers if isinstance(handler, logging.FileHandler))
        return logging.getLogger(name)

    def close_handlers() -> None:
        for handler in handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()

    config.add_cleanup(close_handlers)
    patch.setattr(helpers, "get_logger", get_logger)


def _articulation_action_env(sim_ctx, robot_cfg) -> Generator["ManagerBasedEnv", None, None]:
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class ActionSceneCfg(InteractiveSceneCfg):
        robot: AssetBaseCfg = robot_cfg

    scene = InteractiveScene(cfg=ActionSceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    try:
        yield cast(ManagerBasedEnv, SimpleNamespace(scene=scene, device="cpu"))
    finally:
        scene.close()


@pytest.fixture()
def panda_action_env(sim_ctx) -> Generator["ManagerBasedEnv", None, None]:
    from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG

    yield from _articulation_action_env(sim_ctx, FRANKA_PANDA_CFG)


@pytest.fixture()
def forwarder_action_env(sim_ctx) -> Generator["ManagerBasedEnv", None, None]:
    from agxcave.agxtasks.forwarder.log_grasping.config.log_grasping_cfg import LogGraspingBoomTipControlEnvCfg

    robot_cfg = LogGraspingBoomTipControlEnvCfg().scene.robot
    # Keep the model's default joint positions so the joints and kinematic chain stay aligned.
    robot_cfg.init_state.joint_pos = None
    yield from _articulation_action_env(sim_ctx, robot_cfg)


@pytest.fixture()
def joint_controller_simulation(monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated native simulation clock for standalone controller tests."""
    import agxSDK

    import agxcave.agxenvs.control.controllers.controller_pd as controller_module

    sim = agxSDK.Simulation()
    monkeypatch.setattr(controller_module, "simulation", lambda: sim)
    return sim
