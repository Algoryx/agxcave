from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .mapping import KeyboardMapping, KeyboardScalarKeyMapping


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
