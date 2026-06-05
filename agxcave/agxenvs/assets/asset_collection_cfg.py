from __future__ import annotations

import random

from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_collection import AssetCollection
from agxcave.agxenvs.utils.agx_math import quat_from_rpy
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class AssetCollectionCfg(AssetBaseCfg):
    """Config for a collection of assets."""

    class_type: type[AssetCollection] = AssetCollection
    assets: dict[str, AssetBaseCfg] = {}


def build_asset_copies_in_region(
    template_cfg: AssetBaseCfg,
    count: int,
    *,
    name_prefix: str,
    position_range: dict[str, tuple[float, float]],
    orientation_range: dict[str, tuple[float, float]] | None = None,
) -> dict[str, AssetBaseCfg]:
    """Clone an asset config multiple times and sample initial poses within a region."""

    orientation_range = orientation_range or {}
    cfgs: dict[str, AssetBaseCfg] = {}

    for index in range(count):
        cfg = template_cfg.copy()
        cfg.name = f"{name_prefix}_{index:03d}"

        plx_model_name = getattr(cfg, "plx_model_name", None)
        if isinstance(plx_model_name, str) and plx_model_name:
            cfg.plx_model_name = f"{plx_model_name}_{index:03d}"

        cfg.init_state.pos = (
            random.uniform(*position_range.get("x", (0.0, 0.0))),
            random.uniform(*position_range.get("y", (0.0, 0.0))),
            random.uniform(*position_range.get("z", (0.0, 0.0))),
        )

        cfg.init_state.rot = quat_from_rpy(
            random.uniform(*orientation_range.get("roll", (0.0, 0.0))),
            random.uniform(*orientation_range.get("pitch", (0.0, 0.0))),
            random.uniform(*orientation_range.get("yaw", (0.0, 0.0))),
        )
        cfgs[cfg.name] = cfg

    return cfgs
