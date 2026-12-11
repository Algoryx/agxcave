from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
import gc
from types import SimpleNamespace
from typing import Any

import pytest


_MIB = 1024 * 1024


@dataclass(frozen=True)
class _MemoryRecord:
    nodeid: str
    before_mib: float
    after_mib: float
    delta_mib: float


_MEMORY_RECORDS = pytest.StashKey[list[_MemoryRecord]]()
_MEMORY_PROCESS = pytest.StashKey[Any]()


def pytest_addoption(parser):
    parser.addoption(
        "--view-agx",
        action="store_true",
        default=False,
        help="Render AGX integration tests instead of running them headless.",
    )
    group = parser.getgroup("agxcave memory")
    group.addoption(
        "--mem-report",
        action="store_true",
        default=False,
        help="Report per-test RSS deltas at the end of the pytest run.",
    )
    group.addoption(
        "--mem-report-top",
        type=int,
        default=20,
        help="Number of highest RSS deltas to show with --mem-report. Use 0 to show all.",
    )
    group.addoption(
        "--mem-delta-threshold-mib",
        type=float,
        default=None,
        help="Fail a test if process RSS grows by more than this many MiB.",
    )
    group.addoption(
        "--mem-rss-limit-mib",
        type=float,
        default=None,
        help="Fail a test if process RSS after teardown exceeds this many MiB.",
    )


def pytest_configure(config):
    config.stash[_MEMORY_RECORDS] = []
    if not _memory_watch_enabled(config):
        return

    try:
        import psutil
    except ImportError as exc:
        raise pytest.UsageError("pytest memory reporting requires psutil to be installed.") from exc

    config.stash[_MEMORY_PROCESS] = psutil.Process()


@pytest.fixture(autouse=True)
def _agxcave_memory_watch(request) -> Generator[None, None, None]:
    config = request.config
    if not _memory_watch_enabled(config):
        yield
        return

    gc.collect()
    before_mib = _rss_mib(config)
    yield
    gc.collect()
    after_mib = _rss_mib(config)
    delta_mib = after_mib - before_mib
    config.stash[_MEMORY_RECORDS].append(
        _MemoryRecord(
            nodeid=request.node.nodeid,
            before_mib=before_mib,
            after_mib=after_mib,
            delta_mib=delta_mib,
        )
    )

    failures = []
    delta_threshold_mib = config.getoption("--mem-delta-threshold-mib")
    if delta_threshold_mib is not None and delta_mib > delta_threshold_mib:
        failures.append(f"RSS delta {delta_mib:.1f} MiB exceeded {delta_threshold_mib:.1f} MiB")

    rss_limit_mib = config.getoption("--mem-rss-limit-mib")
    if rss_limit_mib is not None and after_mib > rss_limit_mib:
        failures.append(f"RSS after test {after_mib:.1f} MiB exceeded {rss_limit_mib:.1f} MiB")

    if failures:
        pytest.fail("; ".join(failures))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not config.getoption("--mem-report"):
        return

    records = sorted(config.stash[_MEMORY_RECORDS], key=lambda record: record.delta_mib, reverse=True)
    if not records:
        return

    top_n = config.getoption("--mem-report-top")
    if top_n > 0:
        records = records[:top_n]

    terminalreporter.section("RSS memory by test")
    terminalreporter.write_line(" delta MiB  after MiB  before MiB  test")
    for record in records:
        terminalreporter.write_line(
            f"{record.delta_mib:10.1f}  {record.after_mib:9.1f}  {record.before_mib:10.1f}  {record.nodeid}"
        )


def _memory_watch_enabled(config) -> bool:
    return (
        config.getoption("--mem-report")
        or config.getoption("--mem-delta-threshold-mib") is not None
        or config.getoption("--mem-rss-limit-mib") is not None
    )


def _rss_mib(config) -> float:
    process = config.stash[_MEMORY_PROCESS]
    return process.memory_info().rss / _MIB


@pytest.fixture()
def sim_ctx():
    pytest.importorskip("agx", reason="AGX Dynamics bindings are required for simulation tests.")
    from agxcave.agxenvs.sim import SimulationContext
    from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
    from agxcave.agxenvs.utils.cleanup import CleanupStack

    with CleanupStack() as cleanup:
        context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
        cleanup.callback(context.close)
        yield context


@pytest.fixture()
def simulation(sim_ctx):
    return sim_ctx.sim


@pytest.fixture()
def application(sim_ctx):
    return sim_ctx.app


@pytest.fixture
def reset_env():
    """Exercise the real reset orchestration without constructing a full task."""
    import torch

    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.managers import (
        CostManager,
        CurriculumManager,
        EventManager,
        RewardManager,
        TeleoperationManager,
        TerminationManager,
    )
    from agxcave.agxenvs.relaxation import ResetRelaxationResult

    class Manager:
        def reset(self):
            return {}

        def compute(self, dt=0.0):
            return 0.0

    class Observation:
        def reset(self):
            self.observations = {"policy": torch.zeros(1)}
            return {}

        def compute(self):
            return {"policy": torch.zeros(1)}

    class Scene:
        scene_decorator = None
        sensors = {}
        viewer = None

        def reset(self):
            pass

        def update_overlay(self, context):
            pass

        def post_reset_relaxation(self):
            return ResetRelaxationResult(steps=0, stable=True)

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._pending_gymnasium_seed = None
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01), decimation=2, costs=None)
    env._sim_ctx = SimpleNamespace(device=torch.device("cpu"), dt=env.cfg.sim.dt, render_interval=0)
    env.scene = Scene()
    env.extras = {}
    env.command_manager = Manager()
    env.curriculum_manager = CurriculumManager(None, env)
    env.action_manager = Manager()
    env.observation_manager = Observation()
    env.reward_manager = RewardManager({}, env)
    env.cost_manager = CostManager(None, env)
    env.event_manager = EventManager(None, env)
    env.termination_manager = TerminationManager({}, env)
    env.teleoperation_manager = TeleoperationManager(None, env)
    env.cost_buf = 0.0
    env.step_count = 37
    env.total_step_count = 137
    env._sim_step_count = 274
    return env
