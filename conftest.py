import sys
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--view-agx",
        action="store_true",
        default=False,
        help="Render AGX integration tests instead of running them headless.",
    )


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
