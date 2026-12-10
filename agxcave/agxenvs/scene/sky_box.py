from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING

import agxRender

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg


class SkyBox:
    def __init__(self, cfg: SkyBoxCfg) -> None:
        image_path = Path(cfg.image_name)
        if image_path.suffix == "":
            image_path = image_path.with_suffix(cfg.file_type)
        if cfg.directory is not None and not image_path.is_absolute():
            image_path = cfg.directory / image_path

        if not image_path.is_file():
            raise FileNotFoundError(f"Skybox environment map not found: {image_path}")
        if not agxRender.setEnvironmentMap(str(image_path)):
            raise RuntimeError(f"agxRender could not load skybox environment map: {image_path}")
