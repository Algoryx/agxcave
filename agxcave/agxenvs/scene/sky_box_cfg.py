# Henrik Wahlström | henrik.wahlstrom@algoryx.com

from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass, MISSING

from .sky_box import SkyBox


@configclass
class SkyBoxCfg:
    """Cubemap skybox using 6 images of type .png or .dds.

    NOTE: Skybox is not rendered if scene decorator has shader state disabled.

    NOTE: Ensure camera far clipping plane is large enough to see skybox.

    File names must match `<image_name><direction><file_type>`, with
    - one file each with `<direction>` one of `negx`, `negy`, `negz`, `posx`,
        `posy`, `posz`
    - all files with `<file_type>` either .png or .dds

    Example:
        file names: `skybox_negx.dds`, etc.
        - `<image_name>`: `skybox_` (NOTE: underline part of name)
        - `<file_type>`: `.dds` (NOTE: dot part of file type)
    """

    class_type: type[SkyBox] = SkyBox

    name: str = "Skybox"
    image_name: str = MISSING
    file_type: Literal[".png", ".dds"] = MISSING
    size: float = 1000.0
    offset: float = 0.0
