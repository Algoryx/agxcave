from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass

from .kinematic_chain import KinematicChain


@configclass
class KinematicChainCfg:
    @configclass
    class OffsetCfg:
        """The offset pose from end-effector frame to the tool-tip.

        On many robots, end-effector or tool-tip frames are fictitious without a corresponding rigid body.
        In such cases, it is easier to define this transform w.r.t. the end-link in the serial kinematic chain.
        For instance, for the Franka Emika arm, the end-effector is defined at an offset to the the
        "panda_hand" frame.
        """

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation w.r.t. the end-effector frame."""
        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        """Quaternion rotation ``(x, y, z, w)`` w.r.t. the end-effector frame."""

    class_type: type[KinematicChain] = KinematicChain

    base_body: str = MISSING

    end_body: str = MISSING

    ee_offset: OffsetCfg | None = None

    offset_from_observer: str | None = None
    """Name of an observer frame on ``end_body`` used to compute the local end-effector offset.
    This typically comes from an OpenPLX MateConnector with ``.agx_observer_frame: true``."""

    def __post_init__(self):
        if self.ee_offset is not None and self.offset_from_observer is not None:
            raise ValueError(
                "KinematicChainCfg accepts only one offset definition: "
                "set either `ee_offset` or `offset_from_observer`, not both."
            )
