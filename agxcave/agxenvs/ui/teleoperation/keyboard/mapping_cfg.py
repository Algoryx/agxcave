from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .keys import RESERVED_KEYS
from .mapping import KeyboardMapping, KeyboardPositionKeyMapping, KeyboardScalarKeyMapping


@configclass
class KeyboardMappingCfg:
    """Base config for keyboard mapping."""

    class_type: type[KeyboardMapping] = KeyboardMapping

    doc: str = MISSING


@configclass
class KeyboardScalarKeyMappingCfg(KeyboardMappingCfg):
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
class KeyboardPositionKeyMappingCfg(KeyboardMappingCfg):
    """Configuration for mapping three pairs of keys to a 3D position.

    Each key-pair controls one axes of the position.
    """

    class_type: type[KeyboardPositionKeyMapping] = KeyboardPositionKeyMapping  # pyright: ignore[reportIncompatibleVariableOverride]

    x: KeyboardScalarKeyMappingCfg = MISSING
    y: KeyboardScalarKeyMappingCfg = MISSING
    z: KeyboardScalarKeyMappingCfg = MISSING
