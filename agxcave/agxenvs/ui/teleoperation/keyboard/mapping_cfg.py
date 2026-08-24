from agxcave.agxenvs.utils.configclass import MISSING, configclass
from ..mapping_cfg import TeleoperationPoseMappingCfg, TeleoperationPositionMappingCfg, TeleoperationScalarMappingCfg
from .keys import RESERVED_KEYS
from .mapping import KeyboardPoseMapping, KeyboardPositionMapping, KeyboardScalarKeyMapping


@configclass
class KeyboardScalarKeyMappingCfg(TeleoperationScalarMappingCfg):
    """Configuration for mapping a pair of keys to a scalar."""

    class_type: type[KeyboardScalarKeyMapping] = KeyboardScalarKeyMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    key_increase: str | int = MISSING
    key_decrease: str | int = MISSING
    min_value: float | None = -1
    """Clamping lower bound. Disabled if None."""
    max_value: float | None = 1
    """Clamping upper bound. Disabled if None."""
    increment: float = 0.1

    def __post_init__(self):
        # Prevent mapping reserved keys.
        for key in RESERVED_KEYS:
            if key in (self.key_increase, self.key_decrease):
                raise ValueError(f"Cannot map the reserved key '{key}' for teleoperation.")


@configclass
class KeyboardPositionMappingCfg(TeleoperationPositionMappingCfg):
    """Configuration for mapping three pairs of keys to a position.

    Each mapping controls one degree of freedom.
    """

    class_type: type[KeyboardPositionMapping] = KeyboardPositionMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: KeyboardScalarKeyMappingCfg = MISSING
    y: KeyboardScalarKeyMappingCfg = MISSING
    z: KeyboardScalarKeyMappingCfg = MISSING


@configclass
class KeyboardPoseMappingCfg(TeleoperationPoseMappingCfg):
    """Configuration for mapping three pairs of keys to a pose.

    Each mapping controls one degree of freedom.
    """

    class_type: type[KeyboardPoseMapping] = KeyboardPoseMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    pos_x: KeyboardScalarKeyMappingCfg = MISSING
    pos_y: KeyboardScalarKeyMappingCfg = MISSING
    pos_z: KeyboardScalarKeyMappingCfg = MISSING

    rot_x: KeyboardScalarKeyMappingCfg = MISSING
    rot_y: KeyboardScalarKeyMappingCfg = MISSING
    rot_z: KeyboardScalarKeyMappingCfg = MISSING
