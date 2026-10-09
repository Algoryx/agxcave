"""
INTERNAL MODELLING SCRIPT.
Drives one joint end-to-end with a smooth sinusoidal velocity profile.
Typical workflow:
1) Run direct prismatic sweeps (the default) to collect hinge/cylinder measurements.
2) Use excavator_kinematics_polyfit.py for plotting and polynomial fitting.
3) Add the fitted polynomials to komatsu_excavator_cfg.py.
4) Run slow sweeps with --validate-mapping to validate fitted hinge commands.
"""

import argparse
import math
from datetime import datetime
from pathlib import Path
import logging
import agx
import agxSDK
from agxPythonModules.utils.environment import simulation, application, init_app

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    KomatsuExcavatorCfg,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.control.controllers import (
    ImplicitJointControllerCfg,
    JointControllerBaseCfg,
    MimicJointControllerCfg,
)
from scripts.excavator_model.joint_overlay import JointOverlay
from scripts.excavator_model.modelling_utils import REAL_RANGES, decorate_scene
from scripts.excavator_model.datalogging import DataLogger

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

# Mechanical joint pairs are needed before any command mapping has been fitted.
HINGE_TO_PRISMATIC = {
    "boom_right_hinge_joint": "boom_right_prismatic_joint",
    "boom_left_hinge_joint": "boom_left_prismatic_joint",
    "arm_hinge_joint": "arm_prismatic_joint",
    "bucket_curl_hinge_joint": "bucket_curl_prismatic_joint",
}


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator endpoint sweep")
    p.add_argument(
        "--joint",
        type=str,
        default="boom_left_hinge_joint",
        help="Hinge or prismatic joint name to sweep.",
    )
    p.add_argument("--duration", type=float, default=15.0, help="Sweep duration (s).")
    p.add_argument(
        "--validate-mapping",
        action="store_true",
        help="Send hinge commands through the fitted mapping instead of collecting direct cylinder sweeps.",
    )
    p.add_argument(
        "--endpoint-eps",
        type=float,
        default=0.01,
        help="Endpoint offset (m for collection, rad for mapping validation).",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="outputs/excavator_kinematics_data",
        help="Output directory for kinematics data.",
    )
    return p.parse_args()


def make_sweep_cfg(validate_mapping: bool = False) -> KomatsuExcavatorCfg:
    cfg = KOMATSU_EXCAVATOR_CFG.copy()
    if not validate_mapping:
        cfg.joint_mappings = {}
    # Direct, undelayed constraint controllers; paired boom cylinders move together.
    controllers: dict[str, JointControllerBaseCfg] = {name: ImplicitJointControllerCfg() for name in cfg.controllers}
    controllers["boom_left_prismatic_joint"] = MimicJointControllerCfg(mimic="boom_right_prismatic_joint")
    controllers["bucket_left_tilt_prismatic_joint"] = MimicJointControllerCfg(
        mimic="bucket_right_tilt_prismatic_joint",
        control_sign=-1.0,
    )
    cfg.controllers = controllers
    return cfg


def build_scene():
    args = parse_args()
    excavator_cfg = make_sweep_cfg(args.validate_mapping)
    robot = excavator_cfg.class_type(excavator_cfg)

    robot.ref_body.setMotionControl(agx.RigidBody.STATIC)

    controller = StepController(
        robot,
        joint_name=args.joint,
        duration=args.duration,
        endpoint_eps=args.endpoint_eps,
        validate_mapping=args.validate_mapping,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    duration_tag = f"{args.duration:.1f}s"
    mode = "validation" if args.validate_mapping else "collection"
    filename = f"{robot.model_name}_{mode}_{controller.hinge_joint_name}_dur_{duration_tag}_{timestamp}.npz"
    output_path = Path(args.output_dir) / filename

    data_logger = DataLogger(output_path=output_path)
    data_logger.add_series_name("command_joint_name", controller.command_joint_name)
    data_logger.add_series_name("hinge_joint_name", controller.hinge_joint_name)
    data_logger.add_series_name("prismatic_joint_name", controller.prismatic_joint_name)
    hinge_joint_name = controller.hinge_joint_name
    prismatic_joint_name = controller.prismatic_joint_name
    ji = robot.joint_interface
    data_logger.add_entries(
        {
            "time": lambda: simulation().getTimeStamp(),  # type: ignore
            "vel_cmd": lambda: controller.current_vel,
            "hinge_pos": lambda: ji.position(hinge_joint_name),
            "hinge_vel": lambda: ji.velocity(hinge_joint_name),
            "prismatic_pos": lambda: ji.position(prismatic_joint_name),
            "prismatic_vel": lambda: ji.velocity(prismatic_joint_name),
        },
        when=agxSDK.StepEventListener.POST_STEP,
    )
    controller.logger = data_logger
    simulation().add(controller)

    simulation().setUniformGravity(agx.Vec3())
    decorate_scene()

    overlay = JointOverlay()
    overlay.add_header("Hinge positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_hinge_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_hinge_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_hinge_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_hinge_joint"))

    overlay.add_blank()
    overlay.add_header("Prismatic positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_prismatic_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_prismatic_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_prismatic_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_prismatic_joint"))


class StepController(agxSDK.StepEventListener):
    def __init__(
        self,
        robot: KomatsuExcavator,
        joint_name: str,
        duration: float,
        endpoint_eps: float = 0.05,
        validate_mapping: bool = False,
    ):
        super().__init__()
        self.robot = robot
        self.duration = max(duration, 1.0e-6)
        self.endpoint_eps = endpoint_eps

        self.hinge_joint_name, self.prismatic_joint_name = self._resolve_joint_pair(joint_name)
        self.command_joint_name = self.hinge_joint_name if validate_mapping else self.prismatic_joint_name
        self.current_vel: float = 0.0
        self.logger: DataLogger | None = None

        self.control_range = (
            REAL_RANGES[self.hinge_joint_name]
            if validate_mapping
            else robot.joint_interface.joints[self.prismatic_joint_name].range_limit
        )
        lo, hi = self.control_range

        if not (math.isfinite(lo) and math.isfinite(hi)) or not 0 <= endpoint_eps < (hi - lo) / 2:
            raise ValueError("Sweep requires finite limits and an endpoint offset smaller than half the range")

        self.start = lo + self.endpoint_eps
        self.end = hi - self.endpoint_eps
        self.span = self.end - self.start
        logger.info(
            "StepController init: joint=%s (hinge=%s, prismatic=%s), duration=%.3fs, "
            "range=[%.4f, %.4f], endpoints=[%.4f, %.4f], span=%.4f",
            joint_name,
            self.hinge_joint_name,
            self.prismatic_joint_name,
            self.duration,
            lo,
            hi,
            self.start,
            self.end,
            self.span,
        )

        self._init_state()

    def post(self, time: float):
        if time >= self.duration:
            self.current_vel = 0.0
            self.robot.set_joint_velocity_target({self.command_joint_name: 0.0})
            if self.logger is not None:
                self.logger.save()
            application().stop()
            simulation().remove(self)
            return

        vel = 0.5 * self.span * (math.pi / self.duration) * math.sin(math.pi * time / self.duration)
        self.current_vel = vel
        self.robot.set_joint_velocity_target({self.command_joint_name: vel})

    def _init_state(self) -> None:
        self.robot.set_joint_positions({self.command_joint_name: self.start})
        simulation().setUniformGravity(agx.Vec3())
        simulation().stepTo(0.5)  # type: ignore
        simulation().setTimeStamp(0.0)  # type: ignore

    def _resolve_joint_pair(self, joint_name: str) -> tuple[str, str]:
        hinge_to_prismatic = HINGE_TO_PRISMATIC
        if joint_name in hinge_to_prismatic:
            return joint_name, hinge_to_prismatic[joint_name]

        prismatic_to_hinge = {v: k for k, v in hinge_to_prismatic.items()}
        if joint_name in prismatic_to_hinge:
            return prismatic_to_hinge[joint_name], joint_name

        raise KeyError(
            f"Joint {joint_name!r} not in hinge_to_prismatic mapping; "
            "pass a hinge or prismatic joint name from that mapping."
        )


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
