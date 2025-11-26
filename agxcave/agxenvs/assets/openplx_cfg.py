from pathlib import Path
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class OpenplxCfg:
    # Related to the OpenPLX model.
    bundle_name: str = MISSING
    model_path: Path | None = None
    signal_interface_name: str = MISSING

    joint_to_agx_constraint_mapping: dict[str, tuple[str, ...]] = MISSING
    agx_to_plx_constraint_mapping: dict[str, str] = MISSING
    agx_constraint_direction: dict[str, int] = {}
    joint_to_plx_joints: dict[str, tuple[str, ...]] = MISSING
    plx_joint_direction: dict[str, int] = {}
