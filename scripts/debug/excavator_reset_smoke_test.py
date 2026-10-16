#  Do a number of resets, with manual stepping.

import sys
import agxPython
import agx
import agxOSG
import agxSDK
import agxIO
import numpy as np
from typing import cast


from agxPythonModules.utils.environment import create_or_set_script_context
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg

# from agxPythonModules.utils.environment import simulation, application, root
# from agxcave.agxenvs.sim import SimulationContext, SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_hinge_angle_history


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = DeformableTerrainCfg(
        terrain_material="sand_1",
        render_heights=True,
        render_compaction=True,
        num_elements_x=300,
        num_elements_y=300,
        element_size=0.1,
        heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg()),
        regenerate_each_episode=True,
    )

    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )

    robot = KOMATSU_EXCAVATOR_CFG


def main(args):
    # Initialize sim, app and root in a manner in which things work
    _, sim, app, root, timer = simple_env_setup(args)

    # Decide which scene configuration to use
    from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import SceneCfg

    scene_cfg = SceneCfg()
    # from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import TrenchingSceneCfg
    # scene_cfg = TrenchingSceneCfg()
    # scene_cfg = SceneCfg()

    # Create scene
    sim_ctx = SimulationContext.create_from_agx_env(sim, app, root, timer=timer)
    scene = InteractiveScene(scene_cfg, sim_ctx=sim_ctx)

    # and some extra things to set up viewer
    if scene_cfg.viewer is not None:
        from agxcave.agxenvs.ui import Viewer

        _ = Viewer(scene_cfg.viewer)

    # Get robot, reset terrain
    robot = scene.assets["robot"]
    assert isinstance(robot, Articulation)
    terrain = cast(DeformableTerrain, scene.terrain)
    terrain.reset()

    num_resets = 10
    reset_steps = 20

    # Do 10 resets
    for reset_counter in range(num_resets):
        # Do random stuff for 10 steps
        for i in range(10):
            # Set random signals
            s = np.random.uniform(-1, 1, 3)
            ctrl = {"boom": s[0], "arm": s[1], "bucket_tilt": s[2]}
            robot.joint_interface.send_actuation(ctrl)
            # Render one frame and process window events
            app.executeOneStepWithGraphics(timer)
            # Take a simulation step
            sim.stepForward()

        # Reset robot, and terrain
        terrain.reset()
        reset(robot)

        # Take steps and observe kinetic energy of the krane
        for i in range(reset_steps):
            energy = 0
            for b in robot._bodies:
                energy += b.getVelocity().length() * b.getMassProperties().getMass()
            print(f"(i, energy):{(i, energy)}")

            # Render one frame and process window events
            app.executeOneStepWithGraphics(timer)
            # Take a simulation step
            sim.stepForward()

        # unset 'set_locked_at_zero_speed' and take some final steps
        robot._set_locked_at_zero_speed(False)
        for i in range(reset_steps):
            # Render one frame and process window events
            app.executeOneStepWithGraphics(timer)
            # Take a simulation step
            sim.stepForward()


def reset(self):
    """
    Reset function/method copied from Komatsu excavator
    """

    reset_bodies(self._bodies, self._body_transforms)
    reset_hinge_angle_history(self._constraints)

    # This is for the entire assembly relative to the world frame
    self._assembly.setPosition(self._assembly_transform.getTranslate())
    self._assembly.setRotation(self._assembly_transform.getRotate())

    # Take a few simulation steps to get in a relaxed state
    self._set_locked_at_zero_speed(True)

    # Reset signals
    zero = dict.fromkeys(self.cfg.joint_names, 0.0)
    self.joint_interface.send_actuation(zero)

    # for i in range(60):
    #     self.sim.stepForward()
    # self._set_locked_at_zero_speed(False)


def simple_env_setup(args):
    """
    Setup sim, app, and root in a simple way.
    Same as in 02_simple_manual_step
    """
    # Initialize AGX (licensing and core setup?)
    init = agx.AutoInit()
    # Create the simulation
    sim = agxSDK.Simulation()

    # Create an 'application'. Handles windows
    app = agxOSG.ExampleApplication()
    # 'Initialize' the application
    app.init(agxIO.ArgumentParser([sys.executable] + args))

    # Turn of autostepping to enable manual control.
    # (Otherwise app.executeOneStepWithGraphics steps simulation as well.)
    app.setAutoStepping(False)

    # Create a high-accuracy timer (passed to rendering step for frame timing)
    timer = agx.HighAccuracyTimer(True)
    # Disable frame rate throttling (behaves strange??)
    app.setTargetFPS(-1)

    # Connect the simulation to the application
    # (without this, the simulation runs without osg/rendering)
    app.initSimulation(sim, True)

    # Get the root node of the scene graph (for adding visuals)
    root = app.getSceneRoot()

    # Set up the Python script context so agxPython.getContext() works in callbacks or utilities.
    # Without this, context-dependent calls (e.g. environment.getSceneRoot()) may fail.
    create_or_set_script_context(sim, app, root)

    # Return 'init' to keep AGX AutoInit alive during the simulation lifetime.
    return init, sim, app, root, timer


if agxPython.getContext() is None:
    main(sys.argv)
