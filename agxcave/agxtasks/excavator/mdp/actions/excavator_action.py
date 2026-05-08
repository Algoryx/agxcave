from __future__ import annotations

from typing import TYPE_CHECKING

from agxcave.agxenvs.mdp.actions.joint_actions import JointAction

if TYPE_CHECKING:
    from . import excavator_action_cfg


class ExcavatorJointVelocityAction(JointAction):
    """
    Joint action term that applies the processed actions to the articulation's joints as velocity
    commands.
    """

    cfg: excavator_action_cfg.ExcavatorJointVelocityActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: excavator_action_cfg.ExcavatorJointVelocityActionCfg, env):
        super().__init__(cfg, env)

    def apply_actions(self):
        joint_action = {}
        for jname, val in zip(self._joint_names, self._processed_actions):
            joint_action[jname] = float(val)
        # set joint velocity targets
        self._asset.set_joint_velocity_target(joint_action)
