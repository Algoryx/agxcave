from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg
from agxcave.agxenvs.control.controllers import JointControllerBaseCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .articulation import Articulation
from .asset_cfg import AssetBaseCfg
from .joint_mapping_cfg import JointMappingCfg
from .kinematic_chain_cfg import KinematicChainCfg


@configclass
class ArticulationCfg(AssetBaseCfg):
    """
    Base config for ANY multi-body asset (robot, excavator, …).
    """

    @configclass
    class InitialStateCfg(AssetBaseCfg.InitialStateCfg):
        """Initial state of the articulation."""

        # #TODO currently unused
        # root velocity
        lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Linear velocity of the root in simulation world frame. Defaults to (0.0, 0.0, 0.0)."""
        ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Angular velocity of the root in simulation world frame. Defaults to (0.0, 0.0, 0.0)."""

        # joint state
        joint_pos: dict[str, float] | None = None
        """Joint positions of the joints. Defaults to 0.0 for all joints."""
        # TODO currently unused
        joint_vel: dict[str, float] | None = None
        """Joint velocities of the joints. Defaults to 0.0 for all joints."""

        rebind: bool = False
        """If true, use this 'state' as the zero reference for the constraints """

    class_type: type[Articulation] = Articulation

    relaxation: RelaxationCfg = RelaxationCfg()

    lock_motors_during_relaxation: bool = False
    """Enable locked-at-zero-speed on hinge and prismatic motors during reset relaxation.

    Reset finalization disables locked-at-zero-speed on these motors.
    """

    plx_cfg: OpenPLXArticulationCfg = MISSING

    reference_body_name: str = MISSING

    ee_frame_name: str | None = None
    """Optional mate connector (observer frame) used as the articulation end-effector frame."""

    joint_names: tuple[str, ...] = ()
    """Joint names exposed for commands and state queries."""

    joint_mappings: dict[str, JointMappingCfg] = {}
    """Optional mappings from commanded joints to actuator joints.

    Used when a command targets one joint, such as a boom hinge, while the controller
    directly drives another joint, such as its hydraulic cylinder.
    """

    init_state: InitialStateCfg = InitialStateCfg()

    controllers: dict[str, JointControllerBaseCfg] = MISSING

    kinematic_chains: dict[str, KinematicChainCfg] = {}
    """Named kinematic chains configured for this articulation."""
