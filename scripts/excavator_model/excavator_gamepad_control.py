"""
INTERNAL MODELLING SCRIPT.
Use this to validate offsets, ranges, and command directions against the real excavator.
It also helps verify actuator dynamics (especially prismatic kinematics).
NOTE: Run excavator_frames.py first to compute offsets/ranges and update the PLX file.
"""

import argparse
import logging

from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_PARTICLE_CFG,
    BUCKET_TERRAIN_CFG,
    KOMATSU_EXCAVATOR_CFG,
    VIEWER_CABIN_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import ArtificialHeightfieldSourceCfg
from agxcave.agxenvs.terrains.artificial_terrains_cfg import MountansInHorizonCfg
from scripts.excavator_model.joint_overlay import JointOverlay
from scripts.excavator_model.gamepad_control import (
    GamepadControl,
    ExcavatorArmGamepadController,
    ExcavatorDriveGamepadController,
)
from scripts.excavator_model.plot_window import PlotWindow


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator endpoint sweep")
    p.add_argument("--model", type=str, default="HingeVelocityExcavator", help="Excavator model.")
    p.add_argument("--cabin-view", action="store_true", help="Uses cabin view.")
    p.add_argument(
        "--plot-joint",
        type=str,
        help="Joint to plot.",
    )
    return p.parse_args()


def build_scene():
    """
    Simple scene with a Komatsu Excavator to validate joint positions, ranges, and motions
    resulting from control commands.
    """

    args = parse_args()

    viewer_cfg = (
        VIEWER_CABIN_CFG
        if args.cabin_view
        else ViewerCfg(
            eye=(16, 3, 5),
            center=(1, 3, 2),
            up=(0, 0, 1),
        )
    )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = viewer_cfg
        robot = KOMATSU_EXCAVATOR_CFG
        terrain = DeformableTerrainCfg(
            heightfield_source=ArtificialHeightfieldSourceCfg(modules=MountansInHorizonCfg())
        )
        bucket_terrain_cm = BUCKET_TERRAIN_CFG
        bucket_particle_cm = BUCKET_PARTICLE_CFG
        track_terrain_cm = TRACK_TERRAIN_CFG

    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application(), root())
    scene = InteractiveScene(SceneCfg(), sim_ctx=sim_ctx)
    _ = Viewer(scene.cfg.viewer)
    scene.reset()

    robot: KomatsuExcavator = scene.get_asset("robot")  # type: ignore

    control = GamepadControl(
        arm_control=ExcavatorArmGamepadController(robot),
        driver_control=ExcavatorDriveGamepadController(robot),
    )
    control.enable(True)

    ji = robot.joint_interface

    # Print stuff to screen
    overlay = JointOverlay()
    overlay.add_header("velocity command")
    for k in control.last_cmd:
        overlay.add_line(k, lambda k=k: control.last_cmd.get(k, float("nan")))

    overlay.add_blank()
    overlay.add_header("Hinge positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_hinge_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_hinge_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_hinge_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_hinge_joint"))
    overlay.add_line("slew", lambda: ji.position("slew_hinge_joint"))

    overlay.add_blank()
    overlay.add_header("Prismatic positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_prismatic_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_prismatic_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_prismatic_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_prismatic_joint"))

    if args.plot_joint is not None:
        plot = PlotWindow()
        joint_names = [args.plot_joint]
        for name in joint_names:
            plot.add_line(
                "Excavator Positions",
                f"{name} pos",
                lambda name=name: ji.position(name),
            )
            plot.add_line(
                "Excavator Velocities",
                f"{name} vel",
                lambda name=name: ji.velocity(name),
            )
            plot.add_line(
                "Excavator Velocities",
                f"{name} cmd",
                lambda name=name: float(control.last_cmd.get(name, 0.0)),
            )


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
