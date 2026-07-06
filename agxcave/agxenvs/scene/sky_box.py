from __future__ import annotations
from typing import TYPE_CHECKING

import agxOSG
from agxPythonModules.utils.environment import root

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg


class SkyBox:
    def __init__(self, cfg: SkyBoxCfg) -> None:
        sky_box = agxOSG.SkyBox(
            name=cfg.name,
            imagename=cfg.image_name,
            filetype=cfg.file_type,
            size=cfg.size,
            offset=cfg.offset,
        )
        root().addChild(sky_box)
