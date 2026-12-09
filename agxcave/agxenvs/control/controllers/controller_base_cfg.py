from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from .controller_base import JointControllerBase


@configclass
class JointControllerBaseCfg(ConfigBase):
    """Configuration for default actuators in an articulation."""

    class_type: type[JointControllerBase] = MISSING

    stiffness: float | None = None
    """Stiffness gains (also known as p-gain) of the joints in the group.

    The behavior of the stiffness is different for implicit and explicit actuators.
    For implicit actuators, the stiffness gets set into the physics engine directly.
    For explicit actuators, the stiffness is used by the actuator model to compute the joint
    efforts.

    If None, the stiffness is the AGX default.
    """

    damping: float | None = None
    """Damping gains (also known as d-gain) of the joints in the group.

    The behavior of the damping is different for implicit and explicit actuators.
    For implicit actuators, the controller converts the damping coefficient
    to AGX attenuation using the actuator stiffness and physics time step.
    For explicit actuators, the damping gain is used by the actuator model to compute the joint
    efforts.

    If None, the damping is AGX default.
    """

    control_sign: float = 1.0
    """Flip the sign of the control signal (+1 or -1)."""
