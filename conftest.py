from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
import gc
import sys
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
def simulation():
    pytest.importorskip("agx", reason="AGX Dynamics bindings are required for simulation tests.")
    import agxSDK
    from agxPythonModules.utils.environment import create_or_set_script_context

    sim = agxSDK.Simulation()
    create_or_set_script_context(sim, None, None)
    return sim


@pytest.fixture()
def application(simulation):
    pytest.importorskip("agx", reason="AGX Dynamics bindings are required for simulation tests.")
    import agxOSG
    import agxIO
    from agxPythonModules.utils.environment import create_or_set_script_context

    application = agxOSG.ExampleApplication()
    agx_args = [sys.executable, "--osgWindow", "0"]

    parser = agxIO.ArgumentParser(agx_args)
    application.init(parser)
    application.setAutoStepping(False)
    application.initSimulation(simulation, True)

    create_or_set_script_context(simulation, application, application.getSceneRoot())
    return application


@pytest.fixture()
def sim_ctx(simulation, application):
    pytest.importorskip("agx", reason="AGX Dynamics bindings are required for simulation tests.")
    from agxcave.agxenvs.sim import SimulationContext

    return SimulationContext.create_from_agx_env(simulation, application, application.getSceneRoot())
