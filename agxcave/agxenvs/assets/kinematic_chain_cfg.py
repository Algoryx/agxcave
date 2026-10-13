from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .kinematic_chain import KinematicChain


@configclass
class KinematicChainCfg(ConfigBase):
    @configclass
    class OffsetCfg(ConfigBase):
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

    ee_frame_name: str | None = None
    """Optional observer frame used to derive the end-effector offset from ``end_body``."""

    ee_offset: OffsetCfg | None = None
    """Explicit end-effector offset relative to ``end_body``. Takes precedence over ``ee_frame_name``."""
