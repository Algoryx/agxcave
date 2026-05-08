import sys

import agx
import agxPython
import agxCollide
import agxOSG

from agxcave.agxenvs.sim.simulation_context import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg

# logging.basicConfig(level=logging.INFO, force=True)
# logger = logging.getLogger(__name__)


def main(args):
    # Setup simulation config
    simulation_cfg = SimulationCfg(
        dt=1 / 60.0,
        headless=False,
    )

    # Create simulation context
    simulation_context = SimulationContext(simulation_cfg, agx_args=[])

    # Setup very simple physics scene
    objects = physics_setup_02(simulation_context.sim, simulation_context.root)
    sphere = objects["sphere"]

    # Render mode is both in config, and as input to SimulationContext...
    for i in range(100):
        print(f"step: {i}")
        print(f"sphere.getPosition():{sphere.getPosition()}")

        # a render option here as well. Have we not set 'render-mode' already!?
        simulation_context.step(render=True)
    simulation_context.close()


def main2(args):
    # Setup simulation config
    simulation_cfg = SimulationCfg(
        dt=1 / 60.0,
        headless=True,
    )

    # Create simulation context
    simulation_context = SimulationContext(simulation_cfg, agx_args=[])

    # Setup very simple physics scene
    objects = physics_setup_02(simulation_context.sim, simulation_context.root)
    sphere = objects["sphere"]

    # Render mode is both in config, and as input to SimulationContext...
    for i in range(100):
        print(f"step: {i}")
        print(f"sphere.getPosition():{sphere.getPosition()}")

        # a render option here as well. Have we not set 'render-mode' already!?
        simulation_context.step(render=False)


def physics_setup_02(sim, root):
    # Add rigidbody and floor
    rb = agx.RigidBody(agxCollide.Geometry(agxCollide.Sphere(0.5)))
    sim.add(rb)
    floor = agx.RigidBody(agxCollide.Geometry(agxCollide.Plane()))
    floor.setMotionControl(agx.RigidBody.STATIC)
    sim.add(floor)
    # Create visuals
    agxOSG.createVisual(rb, root)
    agxOSG.createVisual(floor, root)

    return {
        "sphere": rb,
        "floor": floor,
    }


if agxPython.getContext() is None:
    main(sys.argv)
    main2(sys.argv)
