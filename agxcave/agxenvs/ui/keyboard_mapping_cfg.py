from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .keyboard_mapping import KeyboardMapping, KeyboardScalarKeyMapping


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
    # TODO: Support None for min/max to disable clambing.
    min_value: float = -1
    max_value: float = 1
    increment: float = 0.1
