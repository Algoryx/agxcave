from pathlib import Path
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class OpenplxCfg:
    '''
    This mapping connects our joint names with the actuated joints defined in the openplx model.
    It is only used during initialization of python Joint Objects.
    '''

    # Related to the OpenPLX model.
    bundle_name: str = MISSING
    model_path: Path | None = None
    signal_interface_name: str = MISSING

    joint_to_plx_joints: dict[str, tuple[str, ...]] = MISSING
    plx_joint_direction: dict[str, int] = {}
