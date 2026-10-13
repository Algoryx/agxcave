from pathlib import Path
from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass, MISSING

from .sky_box import SkyBox


@configclass
class SkyBoxCfg(ConfigBase):
    """Cube map skybox using 6 images of type .png or .dds.

    NOTE: Ensure camera far clipping plane is large enough to see skybox.

    File names must match `<image_name><direction><file_type>`, with
    - one file each with `<direction>` one of `negx`, `negy`, `negz`, `posx`,
        `posy`, `posz`
    - all files with `<file_type>` either .png or .dds

    Images must be specified related to any of the following locations:
    - current working directory
    - directory already in the AGX environment, e.g., `<AGX_DATA_DIR>/textures/`
    - directory specified in this config

    Subdirectories can also be included in the file name.

    Example:

    files: `directory/skybox_negx.dds`, etc.
    1. Directory in name:
        - `<image_name>`: `directory/skybox_` (NOTE: underline part of name)
        - `<file_type>`: `.dds` (NOTE: dot part of file type)
    2. Directory separately specified:
        - `<directory>`: `directory`
        - `<image_name>`: `skybox_`
        - `<file_type>`: `.dds`
    """

    class_type: type[SkyBox] = SkyBox

    name: str = "Skybox"
    image_name: str = MISSING
    file_type: Literal[".png", ".dds"] = MISSING
    directory: Path | None = None
    """Image directory."""
    size: float = 1000.0
    """Size of projected-onto sphere.

    NOTE: If increased, ensure camera far clipping plane is far enough.
    """
    vertical_offset: float = 0.0
    """Offset of projected-onto sphere. Non-zero values causes distortions."""
