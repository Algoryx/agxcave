from __future__ import annotations

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .joint_mapping import JointMapping, PolynomialJointMapping


@configclass
class JointMappingCfg(ConfigBase):
    """Configuration for a mapping from a commanded joint to an actuator joint."""

    class_type: type[JointMapping] = MISSING
    """Runtime mapping implementation constructed by :class:`JointInterface`."""

    actuator_joint: str = MISSING


@configclass
class PolynomialJointMappingCfg(JointMappingCfg):
    """Configuration for a polynomial mapping from a commanded joint to an actuator joint."""

    coefficients: tuple[float, ...] = MISSING

    class_type: type[JointMapping] = PolynomialJointMapping
