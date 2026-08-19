from __future__ import annotations
from typing import TYPE_CHECKING

import agxIO
import agxOSG
from agxPythonModules.utils.environment import root

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg


class SkyBox:
    def __init__(self, cfg: SkyBoxCfg) -> None:
        if cfg.directory is not None:
            # The skybox only looks for cube maps via the AGX environment.
            environment: agxIO.Environment = agxIO.Environment.instance()
            paths: agxIO.FilePathContainer = environment.getFilePath(environment.RESOURCE_PATH)
            paths.addFilePath(str(cfg.directory))  # pyright: ignore[reportArgumentType]

        sky_box = agxOSG.SkyBox(
            name=cfg.name,
            imagename=cfg.image_name,
            filetype=cfg.file_type,
            size=cfg.size,
            offset=cfg.vertical_offset,
        )
        root().addChild(sky_box)
