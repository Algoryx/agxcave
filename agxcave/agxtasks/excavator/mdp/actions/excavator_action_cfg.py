from typing import Literal
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg

from . import excavator_action


@configclass
class ExcavatorJointVelocityActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = excavator_action.ExcavatorJointVelocityAction

    joint_names: tuple[
        Literal[
            "boom_left_hinge_joint",
            "boom_left_prismatic_joint",
            "arm_hinge_joint",
            "arm_prismatic_joint",
            "bucket_curl_hinge_joint",
            "bucket_curl_prismatic_joint",
            "bucket_rot_hinge_joint",
            "bucket_left_tilt_prismatic_joint",
            "slew_hinge_joint",
        ],
        ...,
    ] = (
        "boom_left_hinge_joint",
        "arm_hinge_joint",
        "bucket_curl_hinge_joint",
        "bucket_rot_hinge_joint",
        "bucket_left_tilt_prismatic_joint",
    )

    exclusive_groups: tuple[tuple[str, ...], ...] = (
        ("boom_left_hinge_joint", "boom_left_prismatic_joint"),
        ("arm_hinge_joint", "arm_prismatic_joint"),
        ("bucket_curl_hinge_joint", "bucket_curl_prismatic_joint"),
    )

    def __post_init__(self):
        selected = set(self.joint_names or ())
        for group in self.exclusive_groups:
            overlap = [name for name in group if name in selected]
            if len(overlap) > 1:
                raise ValueError(
                    "ExcavatorJointVelocityActionCfg.joint_names must not select "
                    f"multiple joints from the same exclusive group: {overlap}"
                )
