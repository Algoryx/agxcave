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
from weakref import WeakValueDictionary

import pytest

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
        from gpu_test_support import require_gpu

        require_gpu(item.session)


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


@pytest.fixture
def preserve_logging(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Restore process-wide logging after tests that run Hydra or configure handlers."""
    # Hydra's dictConfig clears named handlers and closes every registered stream.
    # Give it temporary registries so existing file handlers stay open across tests.
    monkeypatch.setattr(logging, "_handlers", WeakValueDictionary())
    monkeypatch.setattr(logging, "_handlerList", [])
    root = logging.getLogger()
    loggers = [root, *(logger for logger in root.manager.loggerDict.values() if isinstance(logger, logging.Logger))]
    states = {
        logger: (logger.level, logger.disabled, logger.propagate, logger.handlers[:], logger.filters[:])
        for logger in loggers
    }
    original_handlers = {handler for logger in loggers for handler in logger.handlers}
    original_disable = root.manager.disable
    try:
        yield
    finally:
        current_loggers = [
            root,
            *(logger for logger in root.manager.loggerDict.values() if isinstance(logger, logging.Logger)),
        ]
        added_handlers = {handler for logger in current_loggers for handler in logger.handlers} - original_handlers
        try:
            default_state = (logging.NOTSET, False, True, [], [])
            for logger in current_loggers:
                level, disabled, propagate, handlers, filters = states.get(logger, default_state)
                logger.setLevel(level)
                logger.disabled = disabled
                logger.propagate = propagate
                logger.handlers[:] = handlers
                logger.filters[:] = filters
            logging.disable(original_disable)
        finally:
            for handler in added_handlers:
                handler.close()


def _articulation_action_env(sim_ctx, robot_cfg) -> Generator["ManagerBasedEnv", None, None]:
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.utils.cleanup import CleanupStack
    from agxcave.agxenvs.utils.configclass import configclass

    @configclass
    class ActionSceneCfg(InteractiveSceneCfg):
        robot: AssetBaseCfg = robot_cfg

    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg=ActionSceneCfg(), sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        yield cast(ManagerBasedEnv, SimpleNamespace(scene=scene, device="cpu"))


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
