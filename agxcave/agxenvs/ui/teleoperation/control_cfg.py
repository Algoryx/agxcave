from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar

from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl
from .mapping_cfg import (
    ActionMappingCfg,
    ScaleModifierMappingCfg,
)

if TYPE_CHECKING:
    from .control import MappingContext

# Define ActionMappingCfgT as a type variable that is ActionMappingCfg or a subclass thereof
# - a type variable is a type that is used with generics
# - it is invariant, meaning e.g. TeleoperationControlCfg[SubClassOfActionMappingCfg] is not valid where
#   TeleoperationControlCfg[ActionMappingCfg] is expected, and vice versa.
ActionMappingCfgT = TypeVar("ActionMappingCfgT", bound=ActionMappingCfg)
ScaleModifierMappingCfgT = TypeVar("ScaleModifierMappingCfgT", bound=ScaleModifierMappingCfg)


@configclass
class TeleoperationControlCfg(Generic[ActionMappingCfgT, ScaleModifierMappingCfgT]):
    """Base configuration for teleoperation control.

    Contains all mapping configurations and should be subclassed for each
    supported device.
    """

    action_mappings: dict[str, ActionMappingCfgT] = {}
    """Mappings that directly control one or more actions.

    The key must match the corresponding action name or action term name. For
    task-space actions, the key must match the name of the action term action
    name. For the remaining actions the key must match the action name, e.g.,
    joint name for a joint action or command name for a vehicle action.
    """

    modifier_mappings: dict[str, ScaleModifierMappingCfgT] = {}
    """Mappings that does not correspond to an action."""

    @property
    def class_type(
        self,
    ) -> type[
        TeleoperationControl[TeleoperationControlCfg[ActionMappingCfgT, ScaleModifierMappingCfgT], MappingContext]
    ]:
        return TeleoperationControl

    def __post_init__(self):
        for name, mapping in self.action_mappings.items():
            if not isinstance(mapping, ActionMappingCfg):
                raise TypeError(f"Mapping {name} is not an action mapping.")
        for name, mapping in self.modifier_mappings.items():
            if not isinstance(mapping, ScaleModifierMappingCfg):
                raise TypeError(f"Mapping {name} is not a modifier mapping.")
