# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal, Tuple

from agxcave.agxenvs.utils.configclass import configclass
from .scene_decorator import SceneDecorator
from .sky_box_cfg import SkyBoxCfg


@configclass
class SceneDecoratorCfg:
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

    enable_logo: bool = False
    enable_shaders: bool = True
    """Whether to use shaders in Simulation Renderer or not, use True with PBR materials e.g.
       Use None if you want to be able to pass --useShaders as cmdline argument to enable instead.
    """
    enable_shadows: bool = False
    shadow_method: Literal[0, 1, 2] = 0

    font_size: float = 0.008
    actions_to_screen: bool = False
    observations_to_screen: bool = False
    rewards_to_screen: bool = False


SCENE_DECORATOR_CFG = SceneDecoratorCfg()
