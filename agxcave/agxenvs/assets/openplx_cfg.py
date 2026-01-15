from pathlib import Path
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class OpenplxCfg:
    """
    The bridge between an OpenPLX model and the python control interface.

    It specifies how control  joints (e.g. ``"boom"``, ``"arm"``) map onto the joints defined
    inside the OpenPLX model.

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
    joint_to_plx_joints:
        Mapping from a 'logical' joint name to one or more joint names in the OpenPLX model.
        Used when building Python joint objects so that a single logical joint (e.g. ``"boom"``)
        can drive multiple physical joints (e.g. left/right boom hinges).
    plx_joint_sign:
        Optional sign convention per PLX joint. Maps a PLX joint name to
        ``+1`` or ``-1`` to flip the direction of actuation if needed.
    """

    bundle_name: str = MISSING
    model_path: Path | None = None
    signal_interface_name: str = MISSING

    joint_to_plx_joints: dict[str, tuple[str, ...]] = MISSING
    joint_scale: dict[str, float] = {}
    joint_offset: dict[str, float] = {}
