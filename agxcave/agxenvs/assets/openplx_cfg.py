from pathlib import Path
from typing import Protocol
from dataclasses import dataclass
from agxcave.agxenvs.utils.configclass import MISSING, configclass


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
class OpenplxCfg:
    """
    The bridge between an OpenPLX model and the python control interface.

    It specifies which OpenPLX bundle or model to load and how joint values are read from it.

    Attributes
    ----------
    bundle_name:
        Name of the OpenPLX bundle to load as defined in the file config.openplx.
    model_path:
        Optional explicit path to the ``.openplx`` file. If ``None`` (recommended), it is derived
        based on a default file structure.
    signal_interface_name:
        Name of the OpenPLX signal interface block that exposes inputs/outputs
        used by the control interface, usually ``signal_interface``.
    read_mode:
        Naming convention used to find the main joint, actuator, and range objects in the
        OpenPLX bundle.
    joint_scale:
        Optional per-joint scale applied when mapping values between OpenPLX and the control
        interface.
    joint_offset:
        Optional per-joint offset applied when mapping values between OpenPLX and the control
        interface.
    """

    bundle_name: str = MISSING
    model_path: Path | None = None
    signal_interface_name: str = MISSING
    read_mode: BundleReadMode = RoboticsReadMode()

    joint_scale: dict[str, float] = {}
    joint_offset: dict[str, float] = {}
