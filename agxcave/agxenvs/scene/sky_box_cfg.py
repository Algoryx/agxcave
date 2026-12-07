from pathlib import Path
from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass, MISSING

from .sky_box import SkyBox


@configclass
class SkyBoxCfg(ConfigBase):
    """Equirectangular environment map used for the renderer sky and lighting.

    The new renderer loads one equirectangular image rather than a six-face
    cubemap. HDR and EXR retain physical lighting values; equirectangular JPEG
    and PNG images are also supported for background-only workshop scenes.

    ``image_name`` may include its extension; otherwise ``file_type`` is
    appended. ``directory`` is prepended to relative image names.
    """

    class_type: type[SkyBox] = SkyBox

    name: str = "Skybox"
    image_name: str = MISSING
    file_type: Literal[".hdr", ".exr", ".jpg", ".jpeg", ".png"] = MISSING
    directory: Path | None = None
    """Image directory."""
    size: float = 1000.0
    """Legacy cubemap setting retained for configuration compatibility; ignored."""
    vertical_offset: float = 0.0
    """Legacy cubemap setting retained for configuration compatibility; ignored."""
