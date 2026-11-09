# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal, Tuple

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from .scene_decorator import SceneDecorator
from .sky_box_cfg import SkyBoxCfg


@configclass
class SceneDecoratorCfg(ConfigBase):
    """
    Configuration for decorating a scene with a specific AGX rendering style.
    """

    class_type: type[SceneDecorator] = SceneDecorator

    # a name to identify this entity
    name: str = "scene_decorator"

    # render background colour
    # NOTE: Can also be vec3, or two colours, or four, to create gradients.
    background_colour: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    sky_box: SkyBoxCfg | None = None
    environment_map: str | None = "resources/minedump_flats_2k.hdr"
    """Ambient lighting and reflections when no sky_box is configured; resolved through AGX search paths."""
    environment_map_intensity: float = 0.75
    """Brightness of the default environment map. Custom skyboxes supply their own lighting."""
    sun_intensity: float = 4.0
    sun_direction: Tuple[float, float, float] = (-0.38, -0.28, 0.88)
    """Direction toward the sun in AGX world coordinates, normalized before use."""
    exposure: float = 1.0
    """Fixed exposure, independent of camera framing and saved viewer settings."""

    enable_logo: bool = False
    enable_shaders: bool = True
    """Whether to use shaders in Simulation Renderer or not, use True with PBR materials e.g."""
    enable_shadows: bool = True
    shadow_method: Literal[0, 1, 2] = 0

    font_size: float = 18.0
    """HUD font size in pixels at a 720 px window height; scales with window height."""
    actions_to_screen: bool = False
    observations_to_screen: bool = False
    rewards_to_screen: bool = False


SCENE_DECORATOR_CFG = SceneDecoratorCfg()
