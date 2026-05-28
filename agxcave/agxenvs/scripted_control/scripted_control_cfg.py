from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass

from .scripted_controller_base import ScriptedControllerBase


@configclass
class ScriptedControllerCfg:
    class_type: type[ScriptedControllerBase] = MISSING
    enabled: bool = True
