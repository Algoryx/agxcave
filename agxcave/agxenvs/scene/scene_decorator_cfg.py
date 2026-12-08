# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal, Tuple

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from .scene_decorator import SceneDecorator
from .sky_box_cfg import SkyBoxCfg


@configclass
class RectangularLightCfg(ConfigBase):
    """A broad light source, such as a ceiling fixture, in world coordinates."""

    position: tuple[float, float, float] = (0.0, 0.0, 3.0)
    """Centre of the light in metres."""
    normal: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Direction the light faces; normalized before use."""
    right: tuple[float, float, float] = (1.0, 0.0, 0.0)
    """Width direction of the light, perpendicular to its normal; normalized before use."""
    width: float = 1.0
    """Light width in metres."""
    height: float = 1.0
    """Light height in metres, measured in its plane."""
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """Light RGB colour; alpha is ignored by agxRender."""
    intensity: float = 1.0
    """Light intensity in agxRender units."""

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Rectangular light width and height must be positive")
        if self.intensity < 0:
            raise ValueError("Rectangular light intensity must be non-negative")


@configclass
class SceneDecoratorCfg(ConfigBase):
    """Scene lighting, rendering effects and text overlays.

    Rendering effect switches use the agxRender defaults explicitly, so a scene
    does not inherit effect settings left by a previous session. Environment
    maps and skyboxes are opt-in resources supplied by individual tasks.
    """

    class_type: type[SceneDecorator] = SceneDecorator
    """Class responsible for applying this configuration."""

    name: str = "scene_decorator"
    """Name identifying this scene decorator."""

    background_colour: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """Solid background RGBA color, used when no skybox is configured."""
    sky_box: SkyBoxCfg | None = None
    """Optional environment image shown as the sky and used for ambient lighting; takes precedence over environment_map."""
    environment_map: str | None = None
    """Optional image for ambient lighting and reflections behind the solid background; None removes the environment map."""
    environment_map_intensity: float = 0.75
    """Brightness multiplier for the environment map, including a configured skybox."""
    sun_intensity: float = 4.0
    """Intensity of the renderer's default directional sun light."""
    sun_color: Tuple[float, float, float, float] = (1.0, 0.96, 0.88, 1.0)
    """RGBA color of the directional sun light."""
    sun_direction: Tuple[float, float, float] = (-0.38, -0.28, 0.88)
    """Direction toward the sun in AGX world coordinates, normalized before use."""
    rectangular_lights: dict[str, RectangularLightCfg] = {}
    """Named area lights created and owned by this decorator; empty leaves the default lighting unchanged."""
    exposure: float = 1.0
    """Exposure multiplier before tone mapping; scales automatic exposure when eye adaption is enabled."""
    enable_eye_adaption: bool = False
    """Adjust exposure automatically to scene brightness."""

    enable_bloom: bool = True
    """Add a glow around bright highlights; enabled by default in agxRender."""
    enable_fog: bool = False
    """Enable the renderer's distance fog."""
    enable_ssgi: bool = False
    """Enable screen-space global illumination for indirect lighting from visible surfaces."""
    enable_ssr: bool = False
    """Enable screen-space reflections using surfaces visible to the camera."""
    enable_raytraced_diffuse: bool = False
    """Enable ray-traced diffuse illumination; requires ray-tracing support."""
    enable_surfel_gi: bool = False
    """Enable surfel-based global illumination for indirect light between surfaces."""
    enable_ddgi: bool = False
    """Enable dynamic diffuse global illumination using light probes; requires ray-tracing support."""
    enable_depth_of_field: bool = False
    """Enable depth-of-field blur while retaining the renderer's focus and lens settings."""
    hud_visible: bool = True
    """Show the entire renderer HUD, including camera sensor images and decorator text."""
    shadow_map_resolution: int = 1024
    """Directional shadow-map resolution in pixels; must be positive. The agxRender default is 1024."""

    enable_logo: bool = False
    """Show the AGX logo in the rendered view and captured images."""
    enable_shadows: bool = True
    """Enable shadows cast by scene lighting."""
    shadow_method: Literal[0, 1] = 0
    """Shadow rendering method: 0 selects shadow maps; 1 selects ray tracing."""

    font_size: float = 18.0
    """Decorator text size in pixels at a 720-pixel window height; scales with window height."""
    actions_to_screen: bool = False
    """Include action names and values in the decorator text overlay."""
    observations_to_screen: bool = False
    """Include observation names and values in the decorator text overlay."""
    rewards_to_screen: bool = False
    """Include reward names and values in the decorator text overlay."""
    info_to_screen: bool = True
    """Include scene information, such as teleoperation keybindings, without hiding camera images."""

    def validate(self):
        if self.shadow_method not in (0, 1):
            raise ValueError("shadow_method must be 0 (shadow maps) or 1 (ray-traced shadows)")
        if self.shadow_map_resolution <= 0:
            raise ValueError("shadow_map_resolution must be positive")


SCENE_DECORATOR_CFG = SceneDecoratorCfg()
