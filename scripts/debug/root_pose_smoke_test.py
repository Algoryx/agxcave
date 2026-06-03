import agx
from agxPythonModules.utils.environment import init_app
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.utils.agx_math import quat_from_rpy
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    KomatsuExcavatorCfg,
)


def build_scene() -> None:
    robot_cfg: KomatsuExcavatorCfg = KOMATSU_EXCAVATOR_CFG.copy()
    robot_cfg.init_state = ArticulationCfg.InitialStateCfg(
        joint_pos={
            "boom_left_hinge_joint": 1.2,
            "boom_right_hinge_joint": 1.2,
            "arm_hinge_joint": -1.5,
            "bucket_curl_hinge_joint": -1.0,
        },
        rot=quat_from_rpy(0.0, 0.0, 0.0),
        pos=(0.0, 0.0, 2.0),
    )

    robot = robot_cfg.class_type(robot_cfg)
    robot.ref_body.setMotionControl(agx.RigidBody.STATIC)  # NOTE
    robot.reset()


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
