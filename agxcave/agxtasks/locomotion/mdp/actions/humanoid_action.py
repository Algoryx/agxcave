from __future__ import annotations

from typing import TYPE_CHECKING

from agxcave.agxenvs.mdp.actions.joint_actions import JointAction

if TYPE_CHECKING:
    from . import humanoid_action_cfg


class HumanoidJointPositionAction(JointAction):
    """Add reference joint positions to policy offsets before applying targets."""

    cfg: humanoid_action_cfg.HumanoidJointPositionActionCfg

    def apply_actions(self) -> None:
        joint_action: dict[str, float] = {
            joint_name: float(offset) + self.cfg.ref_p[joint_name]
            for joint_name, offset in zip(self._joint_names, self._processed_actions)
        }
        self._asset.set_joint_position_target(joint_action)
