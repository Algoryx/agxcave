from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .openplx_load import OpenPLXArticulation, OpenPLXLoad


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
class OpenPLXLoadCfg:
    """
    Configuration for loading an OpenPLX model.

    Attributes
    ----------
    bundle_name:
        Name of the OpenPLX bundle for the asset. This is mainly descriptive and follows
        the bundle name defined in the corresponding ``config.openplx`` file.
    model_name:
        Name of the model to load and resolve inside the OpenPLX file.
    model_path:
        Path to the ``.openplx`` file containing the model definitions to load.
    additional_bundle_paths:
        Paths to any additional custom bundle dependencies.

    """

    class_type: type[OpenPLXLoad] = OpenPLXLoad
    bundle_name: str = MISSING
    model_name: str = MISSING
    model_path: Path = MISSING
    additional_bundle_paths: Sequence[Path] = ()


@configclass
class OpenPLXArticulationCfg(OpenPLXLoadCfg):
    """
    Configuration for the bridge between an OpenPLX model and the Python control layer.

    This specifies which ``.openplx`` file to load, which OpenPLX signal interface to use,
    how joint-related simulation objects are looked up, and how joint values are mapped
    between the OpenPLX model and Python.

    Attributes
    ----------
    bundle_name:
        Name of the OpenPLX bundle for the asset. This is mainly descriptive and follows
        the bundle name defined in the corresponding ``config.openplx`` file.
    model_path:
        Path to the ``.openplx`` file containing the model definitions to load.
    additional_bundle_paths:
        Paths to any additional custom bundle dependencies.
    signal_interface_name:
        Name of the OpenPLX signal interface block exposing the inputs/outputs used
        by the Python control interface, usually ``signal_interface``.
    read_mode:
        Naming convention used when looking up the main joint constraint, actuator,
        and range objects for each configured joint.
    joint_scale:
        Optional per-joint scale applied when mapping values between the OpenPLX
        simulation objects and the Python control interface.
    joint_offset:
        Optional per-joint offset applied when mapping values between the OpenPLX
        simulation objects and the Python control interface.
    """

    class_type: type[OpenPLXLoad] = OpenPLXArticulation
    signal_interface_name: str = MISSING
    read_mode: BundleReadMode = RoboticsReadMode()

    joint_scale: dict[str, float] = {}
    joint_offset: dict[str, float] = {}
