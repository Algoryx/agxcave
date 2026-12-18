from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .openplx_load import OpenPLXArticulation, OpenPLXLoad, OpenPLXWithSignalInterface


class BundleReadMode(Protocol):
    main_suffix: str
    actuator_suffix: str
    range_suffix: str


@dataclass
class RoboticsReadMode:
    main_suffix: str = ".mate"
    actuator_suffix: str = ".actuator"
    range_suffix: str = ".range"


@dataclass
class Physics3DReadMode:
    main_suffix: str = ""
    actuator_suffix: str = "_actuator"
    range_suffix: str = "_range"


@configclass
class OpenPLXLoadCfg(ConfigBase):
    """Configuration for loading an OpenPLX model."""

    class_type: type[OpenPLXLoad] = OpenPLXLoad

    namespace: str | None = MISSING
    """Namespace used for object names.

    The namespace is dictated by the model's relation to the config:
    - if no `config.openplx` exists, use `None`, or `""`.
    - if model share directory with config.openplx, use the bundle name.
    - if the model is in subdirectory `Bar` of bundle `Foo`, use `"Foo.Bar"`.
    """

    model_name: str = MISSING
    """Name of the model to load and resolve inside the OpenPLX file."""

    model_path: Path = MISSING
    """Path to the ``.openplx`` file containing the model definitions to load."""

    visible: bool = True
    """Allow mapping imported visuals into the scene."""

    additional_bundle_paths: Sequence[Path] = ()
    """Paths to any additional custom bundle dependencies."""

    def get_full_model_name(self) -> str:
        """Returns fully qualified name of the selected OpenPLX model."""
        namespace = self.namespace or ""
        return f"{namespace}.{self.model_name}"

    def get_full_name(self, object_path: str) -> str:
        """Returns fully qualified name of an object in the selected model.

        :param object_path: Dot-separated path relative model, e.g.,
            `Body.B1_ObserverBase`
        """
        return f"{self.get_full_model_name()}.{object_path}"


@configclass
class OpenPLXWithSignalInterfaceCfg(OpenPLXLoadCfg):
    """Configuration for loading an OpenPLX model with a signal interface."""

    class_type: type[OpenPLXWithSignalInterface] = OpenPLXWithSignalInterface

    signal_interface_name: str = MISSING
    """Name of the OpenPLX signal interface block exposing the inputs/outputs used
        by the Python control interface, usually ``signal_interface``."""


@configclass
class OpenPLXArticulationCfg(OpenPLXWithSignalInterfaceCfg):
    """Configuration bridging an OpenPLX articulation and the Python control layer."""

    class_type: type[OpenPLXArticulation] = OpenPLXArticulation

    read_mode: BundleReadMode = RoboticsReadMode()
    """Naming convention used when looking up the main joint constraint, actuator,
        and range objects for each configured joint."""

    joint_scale: dict[str, float] = {}
    """Optional per-joint scale applied when mapping values between the OpenPLX
        simulation objects and the Python control interface"""

    joint_offset: dict[str, float] = {}
    """Optional per-joint offset applied when mapping values between the OpenPLX
        simulation objects and the Python control interface"""
