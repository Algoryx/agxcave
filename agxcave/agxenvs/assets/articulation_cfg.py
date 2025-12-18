from typing import Literal
from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg

from .asset_cfg import AssetBaseCfg
from .articulation import Articulation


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

        prefer: Literal["hinge", "prismatic"] = "prismatic"
        """
        Some joint groups have both prismatic and hinge constraints, e.g. an excavator boom
        joint with two hinges and two prismatics
        """

    class_type: type = Articulation

    plx_model_name: str = MISSING
    plx_cfg: OpenplxCfg = MISSING

    # joint names & defaults
    joint_names: tuple[str, ...] = ()

    init_state: InitialStateCfg = InitialStateCfg()

    # TODO Should be set only in the openplx model.
    joint_force_limits: dict[str, tuple[float, float]] = {}
