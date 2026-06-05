from dataclasses import MISSING

from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.openplx_rigid_body import OpenPlxRigidBody
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class OpenPlxRigidBodyCfg(AssetBaseCfg):
    """Config for a passive rigid body loaded from an OpenPLX file."""

    class_type: type = OpenPlxRigidBody
    plx_cfg: OpenplxCfg = MISSING
    body_name: str = MISSING
    plx_model_name: str | None = None
