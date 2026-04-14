from __future__ import annotations
from typing import TYPE_CHECKING
from agxcave.agxenvs.mdp.actions.joint_actions import JointAction

if TYPE_CHECKING:
    from . import humanoid_action_cfg


# we add the action output of the neural network to the default position to calculate the desired position. Supposedly, the agxCave internal PD will do the rest and calculate the necessary torques to get there?
class HumanoidJointPositionAction(JointAction):
    """
    Takes the processed neural network output, adds the default reference
    positions, and sends it to the AGX Articulation as position targets.
    """
    cfg: humanoid_action_cfg.HumanoidJointPositionActionCfg

    def __init__(self, cfg: humanoid_action_cfg.HumanoidJointPositionActionCfg, env):
        super().__init__(cfg, env)

    def apply_actions(self):
        """Called every control step to apply the action to the simulation."""
        joint_action = {}
        
        for jname, val in zip(self._joint_names, self._processed_actions):
            # _processed_actions already has the neural network's action * scale
            # We add the rest angle (ref_P) exactly like Omar did!
            target_pos = float(val) + self.cfg.ref_p[jname]
            joint_action[jname] = target_pos
            
        # Send it to the Articulation asset through the joint_interface to reach the PD controllers
        self._asset.joint_interface.set_position_target(joint_action)