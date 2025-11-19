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
    constraint_to_motor_mapping: dict[str, str] = MISSING
    constraint_direction: dict[str, int] = {}
