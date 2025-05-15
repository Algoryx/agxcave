import sys
import inspect
from dataclasses import dataclass, field
from typing import Type, Tuple, Dict
from env.excavator_control import VelocityControl


@dataclass
class EnvConfig:
    num_observations: int = 2
    num_actions:      int = 5


@dataclass
class ControlConfig:
    action_keys: Tuple[str, ...] = (
        "spin",
        "boom",
        "arm",
        "bucket",
        "bucket_rot",
    )
    controller: Type = VelocityControl


@dataclass
class ExcavatorDefaultConfig:
    name:       str             = 'default'
    env:        EnvConfig       = field(default_factory=EnvConfig)
    control:    ControlConfig   = field(default_factory=ControlConfig)


_this_module = sys.modules[__name__]

CONFIGS: Dict[str, Type[ExcavatorDefaultConfig]] = {
    cls.name: cls
    for _, cls in inspect.getmembers(_this_module, inspect.isclass)
    if issubclass(cls, ExcavatorDefaultConfig)
}