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
    """Route LeRobot logs to a temporary file per process before test collection."""

    # Initialize PyArrow before LeRobot's policy stack to avoid a Windows
    # startup crash caused by PyArrow 24's bundled mimalloc. See
    # _plan/lerobot-windows-startup.md for more details.
    import pyarrow  # noqa: F401

    directory = TemporaryDirectory(prefix="agxcave-pytest-logs-")
    config.add_cleanup(directory.cleanup)
    logger = logging.getLogger("lerobot")
    original_level = logger.level
    handler = logging.FileHandler(Path(directory.name) / "lerobot.log")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def close_handler() -> None:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(original_level)

    config.add_cleanup(close_handler)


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
