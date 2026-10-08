from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass


@configclass
class KeyboardCommandControlCfg(ConfigBase):
    """Configuration for incremental keyboard control of a command term."""

    @configclass
    class CommandKeyMappingCfg(ConfigBase):
        """Configuration for a single command dimension mapping."""

        index: int = MISSING
        key_positive: str | int = MISSING
        key_negative: str | int = MISSING
        doc: str = MISSING
        increment: float = 0.1
        max_value: float = 1.0
        min_value: float = -1.0

    command_term_name: str = MISSING
    command_mappings: dict[str, CommandKeyMappingCfg] = MISSING
    reset_key: str | int = "z"
