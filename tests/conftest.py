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

import gpu_test_support

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-rendering-tests",
        action="store_true",
        help="Trust a known-working GPU when a memory-capped AGX renderer probe is unavailable.",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Check marked tests before pytest's runner starts fixture setup."""
    if item.get_closest_marker("requires_gpu") is not None:
        gpu_test_support.require_gpu(item.session)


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
